# POPSIM-Transport-Predictor

Benchmarking hybrid physics architectures for tasks related to full-shot transport prediction.

We desire models which can predict the evolution of the plasma state according to future actuator control signals.
Such control-oriented models enable using Model Predictive Control (MPC) and Reinforcement Learning (RL) to design feedforward trajectory targets which avoid instabilities.
This has been demonstrated to work in the past for several different tasks on multiple tokamaks.
However, these studies largely trained and developed their models using data from the same tokamak on which they were deployed (thousands of shots in some instances). This is only possible because the consequences of failure on present-day experimental tokamaks are low. This will *not* be the case for next-generation tokamaks which operate at significantly higher plasma current and stored energy.
Before using MPC+RL for trajectory optimization on a next-generation tokamak, we must have confidence that the models we are using can achieve good predictive performance without training data from hazardous operating regimes (and preferably with as little data from the target device as possible).

My work focuses on Neoclassical Tearing Modes (NTMs), which are pressure-driven instances of magnetic reconnection that grow into magnetic islands.
NTM stability is influenced by kinetic profiles of temperature and density.
The idea is that if we can understand how actuators available on a next-generation tokamak influence the kinetic profiles, we can design trajectories which are more passively stable against NTM onset.
(Note that this also requires a model which infers NTM stability from profiles, which is ongoing work)

Predicting kinetic profiles is essentially predicting particle and energy transport, hence the name of this repo.

# Studies

The goal of each of these study types is to compare the performance of various model architectures when trained on a lot of data from several source devices and a small amount of data from a separate target device.

In particular, we aim to answer the following questions:

### 1: Which model architecture is best at domain adaptation?

The Scientific Machine Learning (SciML) paradigm describes model architectures which have some physics structure included in them (like a neural differential equation). The structure imposes an inductive bias on the model predictions, which enables these models to train faster and/or extrapolate better outside their training domain than an unstructured model (like a multilayer perceptron or a transformer). The risk is that this inductive bias could hinder the models from capturing certain phenomena, but as long as the physics structure chosen is a reasonably good approximation of the system we're trying to predict then that shouldn't be too much of an issue.

My hypothesis is that SciML / hybrid physics models will do well when there is little data from the target domain. However, if there is plentiful target data then the expressiveness of purely data-driven models will likely enable them to do better.

### 2: Is data from other devices needed at all / can we reach good predictability quickly from nothing (exnihilo) on the target device?

Curating multi-device datasets is extremely challenging. Considerations must be taken to handle differences in geometries, diagnostics, actuators, and (most difficult of all) data sharing agreements. If we could get away with training models on a few low-hazard shots from the target device, that would be excellent. I'm not expecting this to be the case, but it's worth investigating.

### 3: If we have a lot of historic data, how many shots are needed from the target device to achieve good predictions?

To answer this question, for each model we do training with an increasing number of shots from the target device. (e.g. 0, 1, 3, 10, 30, 100, etc.). This is on a per-shot basis because that is the meaningful unit for tokamak operations. If you run a shot, you get all the data from that shot. Shots are added in order of increasing hazard, to mimic the commissioning phase of a future high-performance tokamak. Ideally, we would like to have all our predictive models trained before going to more hazardous operating scenarios.

### 4: What feature set should we choose to train our models?

The raw input features (plasma current, toroidal field, major and minor radii, etc.) from different devices are wildly different, which can be problematic for data-driven models. There are many ways to process the input features to maintain the same dimensionality but have better domain overlap, and we will compare the results for the following:
- Engineering: No normalization. Ip, Wtot, R_geo, a_minor, etc. are in their original units
- Dimensionless-zero: Convert to dimensionless parameters like q_star, beta_t, epsilon, etc, with the final 'ignorable parameter' set to 0
- Dimensionless-fgw: Ignorable parameter is the Greenwald fraction
- Dimensionless-debye: Ignorable parameter is the debye length over minor radius
- Dimensionless-atomic: Ignorable parameter is temperature over Rydberg energy
- Dimensionless-embedding: Small 2x4 network takes one-hot encodings of the source devices

### 5: What statistical normalization should we apply to the feature set?

Even with dimensionless parameters, the magnitudes of various inputs can be somewhat different.
From our testing, data-driven models perform best when the inputs are of order unity.
There are several statistical methods we could use to 
- Log: Put everything through a log scale. For this study all parameters are positive, but triangularity sometimes get close to 0 so we do $\log(1+\delta)$ to ensure no blowups.
- Z-Score:
- Z-Score: Within each device, normalize each variable to zero mean and unit variance.
- Impute: Similar to Z-Score but based on medians and other things
- CORAL: Correlation alignment algorithm (https://arxiv.org/abs/1612.01939) to align the covariances of source and target domains

### 6: How should we be training our networks for a new domain?

Many methods exist to take a data-driven model trained in one domain and adapt it to a new domain. Here, we investigate three:
- Addition: The model is trained once on a dataset which includes both historic data and target data. Samples are unweighted.
- Weighted: The model is trained once on a dataset which includes both historic data and target data. The samples are weighted such that the target ones are more important.
- Finetune: The model is trained for many epochs on historic data, and the training is continued with a reduced learning rate using target data.

## Study 1: Time-dependent power balance

Time-dependent stored energy prediction. Given the present timestep's stored energy and controllable input signals, predict the change in stored energy to the next timestep.

The input signals are Ip_MA, B_geo, ne20, P_aux_MW, and shaping (R_geo, a_minor, and kappa_V, the elongation of the plasma volume).
These signals were chosen since they are present in the H89/H98 scaling laws which we are comparing against.

Four model architectures investigated:

1: SciML-Taue-ScalingLaw: Predicting energy confinement time with H89/H98 scaling laws, and a network that blends them, informed by the heating power over an L-H threshold power. Since the H98 scaling law takes a 'P_abs' but we can only directly control 'P_aux', it also has a network which predicts the ohmic power from the remaining inputs (essentially Ip * network).

2: SciML-taue-NN: Predicting energy confinement time with a neural network. Change in stored energy is P_oh + P_aux - P_rad - P_cond, where P_cond = Wtot / tau_e. tau_e very difficult to figure out from first principles, so use a neural network. In addition, P_oh and P_rad can't be directly controlled from our inputs, so have networks which predict their values (essentially Ip * network and ne * network).

3: DD-MLP: Directly predict change in stored energy from a neural network (in this case, a simple multilayer perceptron). Has all the same inputs as the other models, but the architecture itself has no physics information.

4: DD-Transformer: Again, just directly predicting change in stored energy with a purely data-driven model, but a different one to compare against the MLP. This network attends over its previous predictions with an embedding to provide information on ordering (most recent vs most distant predictions).

We also compare the different data normalization methods, where normalization is implemented as a POPSIM module. This is done since each model above may need real-valued units as well as those which are normalized for input to a neural network. Dimensionality is maintained so no new information is being provided. In addition, the normalization methods are set up via configuration parameters that are chosen based on only the available training data so there is no out-of-domain information obtained from this processing.

## Study 2: Time-independent profile prediction

For this study, the inputs are Ip_MA, B_geo, ne20, the stored energy, and shaping (R_geo, a_minor, kappa_V, delta_top, delta_bot).
This is similar to the plasma control system setup you might see on a present-day experimental device like DIII-D.
Feedforward targets are given for each of the above quantities, so you have a reasonably good idea of what they will be in the future.
The goal of the model is then to predict what the 1D profiles of temperature and density will be for a given set of inputs.

Four model architectures are investigated:

1: SciML-Shape (K-Means or PCA): From only the training data, determine the dominant profile shapes. Then use a small neural network to determine how they are added together to produce the predicted profile. Since the shapes are normalized, they are scaled back to physical quantities using the inputs (line-averaged density and an estimate of temperature from the prescribed stored energy).

2: DD-MLP: Go directly from inputs to output profiles with an unstructured neural network.

3: DD-Random feature: Go directly from inputs to output profiles through a fixed set of random features of the inputs. The random features are untrained, only the weights in the linear readout layer are updated. It is memoryless: one timeslice of inputs gives one profile, and no state is carried between timeslices.

4: SciML-TORAX: Utilize a fast, differentiable transport code to predict profiles. The inputs to TORAX are geometry, boundary conditions, particle/energy sources and sinks, and the transport coefficients. These are computed from the input features where possible, and predicted with small neural networks otherwise. The kinetic profiles start as an initial parabolic guess, and then the transport solver iterates them for a few timesteps until they relax into the final shape which is taken as the prediction.

## Study 3: Time-dependent profile prediction

1: SciML-taue-shape: A combination of the SciML-taue-nn time-dependent power balance and SciML-shape time-independent profile prediction models. The power balance predicts the evolution of stored energy, which is converted to beta for the time-independent profile prediction of a given timestep.

2: SciML-TORAX: The TORAX model runs forward for the entire duration of the segment, with geometry and aux heating power updated each timestep according to the inputs.

3: DD-Transformer:

4: DD-Reservoir:

5: DD-CNN:

# Repo Organization:

Robots, see `CLAUDE.md`. Fellow humans, read on.

## `transport_study/datasets`

Creation of the study datasets for C-Mod, MAST, DIII-D, and TCV.
Every device is built by [transport-validation-datasets](https://github.com/MIT-PSFC/transport-validation-datasets), and `StoreWorkflow` here only selects the signals the studies read from its store, so running it needs the device's transport-validation-datasets store.

MAST is publicly hosted so anyone can create the dataset for that device.
At some point `TODO(ZanderKeith)` I would like to release the full C-Mod and MAST datasets used in the studies presented at ICDDPS 2026 and APS-DPP 2026.

It is unlikely I will be able to release the DIII-D and TCV datasets.

See `transport_study/datasets/dataset_creation.md` for more info.

## `transport_study/modules`

All the POPSIM modules, training run builders, and configs used in the three studies.

## `transport_study/orchestration`

The `Study` class is the workflow that goes from datasets to trained models and their performance statistics. Each study type described above implements a subclass of `Study` to handle its unique model and data setup.

This section also has helper functions for launching SLURM jobs and hyperparameter tuning using WandB.

## `transport_study/power_balance_transfer`, `transport_study/profile_transfer`, `transport_study/transport_transfer`

Everything unique to each study type, primarily module setup and plotting.

# Misc. Notes from the Author

I am not completely satisfied with how things are set up right now. The workflows are a consequence of my development environment and as such might be tricky to adapt. I've attempted to make the structure general where possible, but as it stands this is a project I made to facilitate my own work on a tight schedule. This whole thing could be iterated upon to smooth out the sharp edges, I simply do not have the bandwidth to do so. I'm still going ahead and releasing this on the off chance someone finds it useful. If you do, please cite the [POPSIM Repo](https://github.com/MIT-PSFC/POPSIM-Public) and its related [arXiv publication](https://arxiv.org/abs/2509.10244).

Every dataset is built by [transport-validation-datasets](https://github.com/MIT-PSFC/transport-validation-datasets), which is where the computationally intensive GP fitting of the C-Mod, MAST and TCV Thomson scattering data lives. The C-Mod and MAST studies read its published stores, TCV and DIII-D its internal ones (no release permission). DIII-D is pulled on OMEGA, which has the DIII-D data servers and the IDA profile database, and TCV from the DEFUSE exports and LIUQE databases on the PSFC NFS.

I run the training orchestration on an interactive node on a compute cluster (either Engaging or OMEGA). This is convenient for testing because whenever something breaks I can just run the study serially to step through the logic with a debugger.

For installation, run `git submodule update --init` (popsim and transport-validation-datasets install from their submodules), then a simple `uv sync` should work, and `uv sync --group gpu` adds the CUDA 13 JAX plugin for GPU nodes. Note: with the CUDA plugin installed, anything that imports JAX hangs on a node without a GPU unless `JAX_PLATFORMS=cpu` is set (the test suite's conftest sets it automatically).

# Generative AI Disclosure

Github Copilot and Claude Code were used for code completion, snippet generation, and refactoring. However, the results of this were carefully vetted. Plots were entirely vibe-coded, but critical functionality (primarily related to data integrity and the training pipeline) has been hand-reviewed by a human.