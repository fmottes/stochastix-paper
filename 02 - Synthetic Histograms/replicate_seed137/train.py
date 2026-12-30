#!/usr/bin/env python3
# coding: utf-8

# In[2]:

# training deps
import os
import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as rng
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import optax
import stochastix as stx
from stochastix.analysis import kde_triangular
from tqdm import trange

os.environ["XLA_PYTHON_CLIENT_MEM_FRACTION"] = "0.9"

# jax.config.update("jax_enable_x64", True)
key = rng.PRNGKey(137)

plt.rcParams["font.size"] = 26

FOLDER = os.path.dirname(os.path.abspath(__file__))
# Get the repository root directory (two levels up from this script)
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

N_SAMPLES = 5000


# In[2]:


class BurstingParams(eqx.Module):
    """Positive-rate parameters for the bursting model.

    Attributes:
        k_on: Promoter switching on rate (G_off -> G_on) [1/time].
        k_off: Promoter switching off rate (G_on -> G_off) [1/time].
        k_tx: Transcription rate when promoter is ON (G_on -> G_on + M) [1/time].
        k_mdeg: mRNA degradation rate (M -> 0) [1/time].
    """

    k_on: float
    k_off: float
    k_tx: float
    k_mdeg: float


def params_from_network(network):
    k_on = network[0].kinetics.k
    k_off = network[1].kinetics.k
    k_tx = network[2].kinetics.k
    k_mdeg = network[3].kinetics.k

    k_on = float(jnp.exp(k_on)) if k_on is not None else k_on
    k_off = float(jnp.exp(k_off)) if k_off is not None else k_off
    k_tx = float(jnp.exp(k_tx)) if k_tx is not None else k_tx
    k_mdeg = float(jnp.exp(k_mdeg)) if k_mdeg is not None else k_mdeg

    return BurstingParams(
        k_on=k_on,
        k_off=k_off,
        k_tx=k_tx,
        k_mdeg=k_mdeg,
    )


# In[3]:


from stochastix import Reaction, ReactionNetwork  # noqa
from stochastix.kinetics import MassAction  # noqa


def build_network(k_on, k_off, k_tx, k_mdeg):
    log_k_on = jnp.log(k_on)
    log_k_off = jnp.log(k_off)
    log_k_tx = jnp.log(k_tx)
    log_k_mdeg = jnp.log(k_mdeg)

    log_k_on = float(log_k_on) if isinstance(k_on, float) else log_k_on
    log_k_off = float(log_k_off) if isinstance(k_off, float) else log_k_off
    log_k_tx = float(log_k_tx) if isinstance(k_tx, float) else log_k_tx
    log_k_mdeg = float(log_k_mdeg) if isinstance(k_mdeg, float) else log_k_mdeg

    network = ReactionNetwork(
        [
            # Correct substrate reactions
            Reaction("G_off -> G_on", MassAction(k=log_k_on, transform=jnp.exp)),
            Reaction("G_on -> G_off", MassAction(k=log_k_off, transform=jnp.exp)),
            Reaction("G_on -> G_on + RNA", MassAction(k=log_k_tx, transform=jnp.exp)),
            Reaction("RNA -> 0", MassAction(k=log_k_mdeg, transform=jnp.exp)),
        ]
    )

    return network


# In[17]:


import pandas as pd  # noqa

# Load the CSV file
csv_path = os.path.join(REPO_ROOT, "data", "telegraph_params_bioplausible_fix_koff.csv")
df_params = pd.read_csv(csv_path)


# In[29]:


from collections import namedtuple  # noqa

DataTuple = namedtuple(
    "DataTuple",
    [
        "true_k_on",
        "true_k_off",
        "true_k_tx",
        "true_k_mdeg",
        "true_rna_mean",
        "true_rna_std",
        "T_ss99",
        "bins",
        "hist",
    ],
)

data_tuples = []
for idx, row in df_params.iterrows():
    true_k_on = row["k_on_min^-1"]
    true_k_off = row["k_off_min^-1"]
    true_k_tx = row["k_tx_min^-1"]
    true_k_mdeg = row["gamma_min^-1"]
    true_rna_mean = row["mean_mRNA"]
    true_rna_var = row["Fano_exact"] * row["mean_mRNA"]
    T_ss99 = row["t_ss_99_min"]

    true_network = build_network(true_k_on, true_k_off, true_k_tx, true_k_mdeg)
    x0 = stx.pytree_to_state(dict(G_off=1, G_on=0, RNA=0), true_network.species)

    true_rna_distr_fn = (  # noqa
        lambda key: stx.stochsimsolve(key, true_network, x0, T=T_ss99)
        .interpolate(T_ss99)
        .x[true_network.species.index("RNA")]
    )

    key, subkeys = jax.random.split(key)
    subkeys = jnp.array(jax.random.split(subkeys, N_SAMPLES))

    true_rna_measurements = eqx.filter_vmap(true_rna_distr_fn)(subkeys)

    true_rna_mean = float(true_rna_measurements.mean())
    true_rna_std = float(true_rna_measurements.std(ddof=1))

    bins, hist = kde_triangular(true_rna_measurements, density=True)

    data_tuples += [
        DataTuple(
            true_k_on,
            true_k_off,
            true_k_tx,
            true_k_mdeg,
            true_rna_mean,
            true_rna_std,
            T_ss99,
            bins,
            hist,
        )
    ]


# In[34]:


def loss_hist_match(true_rna_hist, true_rna_bins, T):
    true_rna_hist = jnp.asarray(true_rna_hist)
    true_rna_bins = jnp.asarray(true_rna_bins)

    n_bins = int(true_rna_bins.shape[0])
    min_max_bin_vals = (true_rna_bins[0], true_rna_bins[-1])

    p = true_rna_hist

    def _loss(network, x0, sim_keys, baseline_keys):
        idx_RNA = network.species.index("RNA")

        def _out(k):
            res = stx.stochsimsolve(
                k,
                network,
                x0,
                T=T,
                solver=stx.DifferentiableDirect(logits_scale=1.0),
            )
            return res.interpolate(T, time_kernel_bw=0).x[idx_RNA]

        sim_rna = eqx.filter_vmap(_out)(sim_keys)

        baseline_rna = eqx.filter_vmap(_out)(baseline_keys)
        baseline_rna = jax.lax.stop_gradient(baseline_rna)

        samples = jnp.concatenate([sim_rna, baseline_rna])

        _, q = kde_triangular(
            samples,
            n_grid_points=n_bins,
            min_max_vals=min_max_bin_vals,
            density=True,
        )

        P = jnp.cumsum(p)
        Q = jnp.cumsum(q)

        cdf_l1 = jnp.sum(jnp.abs(P - Q))
        kl_div = jnp.sum(p * (jnp.log(p) - jnp.log(q)))

        return cdf_l1, kl_div

    return _loss


# In[35]:


def train(
    key,
    network,
    x0,
    LOSS_FN,
    EPOCHS=20,
    BATCH_SIZE=32,
    LEARNING_RATE=1e-3,
    N_BASELINE=1000,
    CRN_EPOCHS_PER_KEY=1,
):
    """Train model with differentiable loss function."""
    loss_and_grads = eqx.filter_value_and_grad(LOSS_FN, has_aux=True)

    losses = jnp.zeros(EPOCHS)
    aux_losses = jnp.zeros(EPOCHS)

    opt = optax.adam(LEARNING_RATE, b1=0.8, b2=0.9)

    opt_state = opt.init(eqx.filter(network, eqx.is_array))

    @eqx.filter_jit
    def make_step(network, opt_state, key):
        sim_key, baseline_key = jax.random.split(key)
        sim_keys = jnp.array(jax.random.split(sim_key, BATCH_SIZE))
        baseline_keys = jnp.array(jax.random.split(baseline_key, N_BASELINE))

        (loss, aux), grads = loss_and_grads(network, x0, sim_keys, baseline_keys)

        params = eqx.filter(network, eqx.is_array)

        updates, opt_state = opt.update(grads, opt_state, params)

        network = eqx.apply_updates(network, updates)

        return network, opt_state, loss.mean(), aux

    # Prepare per-epoch RNG keys once according to CRN policy
    # - CRN_EPOCHS_PER_KEY == -1: reuse the same key for all epochs (full CRN)
    # - CRN_EPOCHS_PER_KEY in {0, 1}: independent key per epoch (no CRN)
    # - CRN_EPOCHS_PER_KEY >= 2: reuse the same key for blocks of epochs, renewing
    #   every CRN_EPOCHS_PER_KEY epochs
    if CRN_EPOCHS_PER_KEY == -1:
        epoch_keys = jnp.tile(key[None, :], (EPOCHS, 1))
    elif CRN_EPOCHS_PER_KEY in (0, 1):
        epoch_keys = jax.random.split(key, EPOCHS)
    else:
        num_blocks = (EPOCHS + CRN_EPOCHS_PER_KEY - 1) // CRN_EPOCHS_PER_KEY
        block_keys = jax.random.split(key, num_blocks)
        block_idx = jnp.arange(EPOCHS) // CRN_EPOCHS_PER_KEY
        epoch_keys = block_keys[block_idx]

    pbar = trange(EPOCHS)
    for epoch in pbar:
        try:
            epoch_key = epoch_keys[epoch]

            network, opt_state, loss, aux = make_step(network, opt_state, epoch_key)

            losses = losses.at[epoch].set(loss)
            aux_losses = aux_losses.at[epoch].set(aux)

            pbar.set_description(f"Loss: {loss:.5f}, aux: {aux:.5f}")

        except KeyboardInterrupt:
            print("Training Interrupted")
            break

    return network, losses, aux_losses


# In[36]:


def fit_one_network(
    key,
    data,
    batch_size=128,
    epochs=50,
    learning_rate=5e-2,
    crn_epochs_per_key=1,
    n_baseline=1000,
):
    key_init, key_train, key_baseline = jax.random.split(key, 3)

    mul_on, mul_tx, mul_mdeg = jnp.exp(
        jax.random.uniform(key_init, (3,), minval=jnp.log(0.2), maxval=jnp.log(5.0))
    )

    k_on_init = data.true_k_on * mul_on
    k_tx_init = data.true_k_tx * mul_tx
    k_mdeg_init = data.true_k_mdeg * mul_mdeg

    network = build_network(k_on_init, float(data.true_k_off), k_tx_init, k_mdeg_init)

    init_params = BurstingParams(
        k_on=float(k_on_init),
        k_off=float(data.true_k_off),
        k_tx=float(k_tx_init),
        k_mdeg=float(k_mdeg_init),
    )

    x0 = dict(G_off=1, G_on=0, RNA=0)
    x0 = stx.pytree_to_state(x0, network.species)

    loss_fn = loss_hist_match(
        data.hist,
        data.bins,
        T=data.T_ss99,
    )

    network, losses, aux_losses = train(
        key_train,
        network,
        x0,
        loss_fn,
        EPOCHS=epochs,
        BATCH_SIZE=batch_size,
        LEARNING_RATE=learning_rate,
        N_BASELINE=n_baseline,
        CRN_EPOCHS_PER_KEY=crn_epochs_per_key,
    )

    return network, losses, aux_losses, init_params


# In[37]:


OptResults = namedtuple(
    "OptResults", ["network", "losses", "aux_losses", "init_params"]
)


# Array mode: STX_NETWORK_INDEX=i fits only network i and saves it to
# FIT_DIR; STX_COLLECT=1 loads all saved fits and runs the post-processing below. With neither
# set, all networks are fitted sequentially in this process. The RNG key is split for every
# network in all modes, so per-network keys and post-processing keys are identical.
import json  # noqa
import sys  # noqa

NETWORK_INDEX = os.environ.get("STX_NETWORK_INDEX")
NETWORK_INDEX = int(NETWORK_INDEX) if NETWORK_INDEX is not None else None
COLLECT = os.environ.get("STX_COLLECT") == "1"
FIT_DIR = os.path.join(FOLDER, "per_network_fits")


def _save_fit(i, res):
    os.makedirs(FIT_DIR, exist_ok=True)
    eqx.tree_serialise_leaves(os.path.join(FIT_DIR, f"net{i:02d}_network.eqx"), res.network)
    jnp.save(os.path.join(FIT_DIR, f"net{i:02d}_losses.npy"), res.losses)
    jnp.save(os.path.join(FIT_DIR, f"net{i:02d}_aux_losses.npy"), res.aux_losses)
    with open(os.path.join(FIT_DIR, f"net{i:02d}_init_params.json"), "w") as f:
        json.dump({k: getattr(res.init_params, k) for k in ("k_on", "k_off", "k_tx", "k_mdeg")}, f)


def _load_fit(i, key_fit, dt):
    # Network skeleton with the same structure as the fitted one (0 training epochs).
    skeleton = fit_one_network(key_fit, dt, epochs=0)[0]
    network = eqx.tree_deserialise_leaves(os.path.join(FIT_DIR, f"net{i:02d}_network.eqx"), skeleton)
    losses = jnp.load(os.path.join(FIT_DIR, f"net{i:02d}_losses.npy"))
    aux_losses = jnp.load(os.path.join(FIT_DIR, f"net{i:02d}_aux_losses.npy"))
    with open(os.path.join(FIT_DIR, f"net{i:02d}_init_params.json")) as f:
        init_params = BurstingParams(**json.load(f))
    return network, losses, aux_losses, init_params

opt_results = []
for i, dt in enumerate(data_tuples):
    key, key_fit = jax.random.split(key)

    if COLLECT:
        opt_results += [OptResults(*_load_fit(i, key_fit, dt))]
        continue
    if NETWORK_INDEX is not None and i != NETWORK_INDEX:
        continue

    print(f"Fitting network {i + 1} of {len(data_tuples)}:")

    network, losses, aux_losses, init_params = fit_one_network(
        key_fit,
        dt,
        batch_size=512,
        epochs=100,
        learning_rate=1e-1,
        crn_epochs_per_key=5,
        n_baseline=int(N_SAMPLES - 512),
    )

    opt_results += [OptResults(network, losses, aux_losses, init_params)]
    if NETWORK_INDEX is not None:
        _save_fit(i, opt_results[-1])

    print("-" * 100)

if NETWORK_INDEX is not None:
    sys.exit(0)


# In[ ]:

opt_losses = jnp.array([o_r.losses for o_r in opt_results])

plt.figure(figsize=(8, 5.5))

plt.plot(opt_losses.mean(axis=0), "r", label="Mean Loss")
plt.plot(opt_losses.T, "r", alpha=0.2)

plt.xlabel("Epoch")
plt.ylabel("Wasserstein-1 Distance")

plt.yscale("log")
plt.tight_layout()

plt.savefig(f"{FOLDER}/telegraph-promoter-losses-hist.pdf", dpi=300)
plt.close()

# In[ ]:

opt_aux_losses = jnp.array([o_r.aux_losses for o_r in opt_results])

plt.figure(figsize=(8, 5.5))

plt.plot(opt_aux_losses.mean(axis=0), "r", label="Mean Loss")
plt.plot(opt_aux_losses.T, "r", alpha=0.2)

plt.xlabel("Epoch")
plt.ylabel("KL Divergence")

plt.yscale("log")
plt.tight_layout()

plt.savefig(f"{FOLDER}/telegraph-promoter-aux-losses-hist.pdf", dpi=300)
plt.close()


# In[39]:


def generate_rna_measurements(key, network, T_SIMULATION, n_measurements=1000):
    x0 = stx.pytree_to_state(dict(G_off=1, G_on=0, RNA=0), network.species)

    rna_distr_fn = lambda key: stx.stochsimsolve(key, network, x0, T=T_SIMULATION).x[  # noqa
        -1, network.species.index("RNA")
    ]

    subkeys = jnp.array(jax.random.split(key, n_measurements))
    rna_measurements = eqx.filter_vmap(rna_distr_fn)(subkeys)

    return rna_measurements


# In[40]:


init_mean_std = []
for i, o_r in enumerate(opt_results):
    key, subkey = jax.random.split(key)

    init_network = build_network(
        o_r.init_params.k_on,
        o_r.init_params.k_off,
        o_r.init_params.k_tx,
        o_r.init_params.k_mdeg,
    )

    rna_meas = generate_rna_measurements(
        subkey,
        init_network,
        data_tuples[i].T_ss99,
        N_SAMPLES,
    )
    init_mean_std += [(float(rna_meas.mean()), float(rna_meas.std(ddof=1)))]

init_mean_std = jnp.array(init_mean_std)


# In[ ]:


estimated_mean_std = []
for i, o_r in enumerate(opt_results):
    key, subkey = jax.random.split(key)

    rna_meas = generate_rna_measurements(
        subkey,
        o_r.network,
        data_tuples[i].T_ss99,
        N_SAMPLES,
    )
    estimated_mean_std += [(float(rna_meas.mean()), float(rna_meas.std(ddof=1)))]

estimated_mean_std = jnp.array(estimated_mean_std)


# In[ ]:


true_mean = []
true_std = []
for dt in data_tuples:
    true_mean += [dt.true_rna_mean]
    true_std += [dt.true_rna_std]

true_mean = jnp.array(true_mean)
true_std = jnp.array(true_std)


# In[ ]:


print("Pearson Coor. Means:", jnp.corrcoef(true_mean, estimated_mean_std[:, 0])[0, 1])
print("Pearson Coor. Stds:", jnp.corrcoef(true_std, estimated_mean_std[:, 1])[0, 1])

plt.figure(figsize=(7, 5.5))

plt.scatter(
    true_mean,
    estimated_mean_std[:, 0],
    marker="s",
    color="b",
    alpha=0.5,
    s=100,
    edgecolor="k",
    label="Mean",
)
plt.scatter(
    true_std,
    estimated_mean_std[:, 1],
    marker="^",
    color="r",
    alpha=0.5,
    s=100,
    edgecolor="k",
    label="Std",
)

plt.scatter(true_mean, init_mean_std[:, 0], marker="s", color="gray", alpha=0.2, s=50)
plt.scatter(true_std, init_mean_std[:, 1], marker="^", color="gray", alpha=0.2, s=50)


# plt.xlim(5e-2, 5e1)
# plt.ylim(5e-2, 5e1)
# plt.plot(plt.xlim(), plt.ylim(), "k--", alpha=0.5)

all_vals = jnp.concatenate(
    [true_mean, true_std, estimated_mean_std.flatten(), init_mean_std.flatten()]
)
lims = (jnp.min(all_vals) / 10, jnp.max(all_vals) * 10)
plt.plot(lims, lims, "k--", alpha=0.5)


plt.xlabel("True")
plt.ylabel("Estimated")

plt.gca().set_aspect("equal", adjustable="box")

plt.xscale("log")
plt.yscale("log")
plt.legend(fontsize=18, loc="upper left")
plt.tight_layout()
plt.savefig(f"{FOLDER}/telegraph-promoter-mean-std.pdf", dpi=300)
plt.close()


# In[42]:


true_k_on = []
true_k_off = []
true_k_tx = []
true_k_mdeg = []
for dt in data_tuples:
    true_k_on += [dt.true_k_on]
    true_k_off += [dt.true_k_off]
    true_k_tx += [dt.true_k_tx]
    true_k_mdeg += [dt.true_k_mdeg]

true_k_on = jnp.array(true_k_on)
true_k_off = jnp.array(true_k_off)
true_k_tx = jnp.array(true_k_tx)
true_k_mdeg = jnp.array(true_k_mdeg)

opt_k_on = []
opt_k_off = []
opt_k_tx = []
opt_k_mdeg = []
init_k_on = []
init_k_off = []
init_k_tx = []
init_k_mdeg = []
for o_r in opt_results:
    opt_params = params_from_network(o_r.network)
    opt_k_on += [opt_params.k_on]
    opt_k_off += [opt_params.k_off]
    opt_k_tx += [opt_params.k_tx]
    opt_k_mdeg += [opt_params.k_mdeg]

    init_k_on += [o_r.init_params.k_on]
    init_k_off += [o_r.init_params.k_off]
    init_k_tx += [o_r.init_params.k_tx]
    init_k_mdeg += [o_r.init_params.k_mdeg]

opt_k_on = jnp.array(opt_k_on)
opt_k_off = jnp.array(opt_k_off)
opt_k_tx = jnp.array(opt_k_tx)
opt_k_mdeg = jnp.array(opt_k_mdeg)
init_k_on = jnp.array(init_k_on)
init_k_off = jnp.array(init_k_off)
init_k_tx = jnp.array(init_k_tx)
init_k_mdeg = jnp.array(init_k_mdeg)


# In[ ]:


def plot_k_comparison(true_k, init_k, opt_k, losses, xlabel, ylabel, save_path=None):
    f_opt_losses = losses[:, -5:].mean(axis=1)

    plt.figure(figsize=(8, 5.5))

    plt.scatter(true_k, init_k, c="gray", s=100, alpha=0.2)
    plt.scatter(
        true_k, opt_k, c=jnp.log10(f_opt_losses), cmap="Reds", edgecolor="k", s=100
    )

    # Calculate Pearson correlation
    k_corr = jnp.corrcoef(true_k, opt_k)[0, 1]

    # Add correlation values to the plot
    plt.text(
        0.05,
        0.95,
        f"Pearson: {k_corr:.3f}",
        transform=plt.gca().transAxes,
        bbox=dict(facecolor="white", alpha=0.8),
        fontsize=20,
    )

    # Set limits based on all values
    all_vals = jnp.concatenate([true_k, opt_k, init_k])
    lims = (jnp.min(all_vals) / 3, jnp.max(all_vals) * 3)

    # lims = (1e-2, 5e1)

    plt.xlim(lims)
    plt.ylim(lims)

    plt.plot(lims, lims, "k--", alpha=0.5)

    plt.xlabel(xlabel)
    plt.ylabel(ylabel)

    cbar = plt.colorbar()
    cbar.set_label("Log10 Final Loss", fontsize=20)
    cbar.ax.tick_params(labelsize=20)

    plt.gca().set_aspect("equal", adjustable="box")

    plt.xscale("log")
    plt.yscale("log")
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300)

    plt.close()


plot_k_comparison(
    true_k_on,
    init_k_on,
    opt_k_on,
    opt_losses,
    "True $k_{on}$",
    "Est. $k_{on}$",
    save_path=f"{FOLDER}/telegraph-promoter-kon.pdf",
)

plot_k_comparison(
    true_k_tx,
    init_k_tx,
    opt_k_tx,
    opt_losses,
    "True $k_{tx}$",
    "Est. $k_{tx}$",
    save_path=f"{FOLDER}/telegraph-promoter-ktx.pdf",
)

plot_k_comparison(
    true_k_mdeg,
    init_k_mdeg,
    opt_k_mdeg,
    opt_losses,
    "True $k_{mdeg}$",
    "Est. $k_{mdeg}$",
    save_path=f"{FOLDER}/telegraph-promoter-kmdeg.pdf",
)


# In[18]:

log = [
    (
        "True_k_on",
        "True_k_off",
        "True_k_tx",
        "True_k_mdeg",
        "True_mean",
        "True_std",
        "Init_k_on",
        "Init_k_off",
        "Init_k_tx",
        "Init_k_mdeg",
        "Init_mean",
        "Init_std",
        "Opt_k_on",
        "Opt_k_off",
        "Opt_k_tx",
        "Opt_k_mdeg",
        "Final_CE_loss",
        "Final_KL_div",
        "Opt_mean",
        "Opt_std",
    )
]

for i in range(len(data_tuples)):
    true_k_on_i = data_tuples[i].true_k_on
    true_k_off_i = data_tuples[i].true_k_off
    true_k_tx_i = data_tuples[i].true_k_tx
    true_k_mdeg_i = data_tuples[i].true_k_mdeg

    true_mean_i = data_tuples[i].true_rna_mean
    true_std_i = data_tuples[i].true_rna_std

    init_k_on_i = float(init_k_on[i])
    init_k_off_i = float(init_k_off[i])
    init_k_tx_i = float(init_k_tx[i])
    init_k_mdeg_i = float(init_k_mdeg[i])

    init_mean_i = float(init_mean_std[i, 0])
    init_std_i = float(init_mean_std[i, 1])

    opt_k_on_i = float(opt_k_on[i])
    opt_k_off_i = float(opt_k_off[i])
    opt_k_tx_i = float(opt_k_tx[i])
    opt_k_mdeg_i = float(opt_k_mdeg[i])

    f_ce_loss_i = float(opt_losses[i, -5:].mean())
    f_kl_div_i = float(opt_aux_losses[i, -5:].mean())

    opt_mean_i = float(estimated_mean_std[i, 0])
    opt_std_i = float(estimated_mean_std[i, 1])

    buff = (
        true_k_on_i,
        true_k_off_i,
        true_k_tx_i,
        true_k_mdeg_i,
        true_mean_i,
        true_std_i,
        init_k_on_i,
        init_k_off_i,
        init_k_tx_i,
        init_k_mdeg_i,
        init_mean_i,
        init_std_i,
        opt_k_on_i,
        opt_k_off_i,
        opt_k_tx_i,
        opt_k_mdeg_i,
        f_ce_loss_i,
        f_kl_div_i,
        opt_mean_i,
        opt_std_i,
    )

    log.append(buff)


# In[ ]:


import pandas as pd  # noqa

df = pd.DataFrame(log[1:], columns=log[0])
df.to_csv(f"{FOLDER}/RESULTS.csv", index=False)

# Save just the losses array to CSV using JAX
jnp.save(f"{FOLDER}/LOSSES.npy", opt_losses, allow_pickle=False)
jnp.save(
    f"{FOLDER}/AUX_LOSSES.npy",
    opt_aux_losses,
    allow_pickle=False,
)
