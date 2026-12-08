# arXiv Daily Digest - 2026-12-08

**Search Period:** Last 7 days  
**Papers Found:** 19

## Summary

This digest covers:
- Serial vs. parallel QNN architectures (expressivity, trainability)
- Fourier analysis of parameterized quantum circuits
- Dynamical Lie algebra (DLA) and QFIM rank theory
- Barren plateaus, overparameterization, near-zero initialization
- Data re-uploading / trainable frequency feature maps
- VQE and Hamiltonian learning

---

## Papers


### [Mitigating Barren Plateaus with Measurement Normalization](http://arxiv.org/abs/2612.02989v1)
**Authors:** Sheng-Chieh Tseng, Samuel Yen-Chi Chen, Ying-Jer Kao  
**Published:** 2026-12-02  
**Updated:** 2026-12-02  
**Categories:** quant-ph  

**Abstract:** Training variational quantum circuits (VQCs) can be hindered by barren plateaus (BPs), where gradients become exponentially suppressed as the system size increases. Here, we introduce the measurement-normalized variational quantum circuit (MNVQC), which applies normalization directly to the vector of quantum measurement outcomes without modifying the underlying circuit ansatz. We show theoreticall...

[View on arXiv](http://arxiv.org/abs/2612.02989v1) | [PDF](https://arxiv.org/pdf/2612.02989v1)

---

### [Quantum Spectral Adapter: Parameter-Efficient Fine-Tuning of Large Language Models via Spectral-Block Parameterized Quantum Circuits](http://arxiv.org/abs/2612.10917v1)
**Authors:** Zhaoqun Sun, Ningyi Xie, Jinshan Zhang et al.  
**Published:** 2026-12-07  
**Updated:** 2026-12-07  
**Categories:** quant-ph, cs.LG  

**Abstract:** Spectral parameter-efficient fine-tuning exploits the spectral structure of pretrained weights to guide task-specific updates, enabling more effective use of a limited trainable parameter budget. However, broader spectral coverage increases the parameter cost of joint dense transformations. We introduce a multi-block spectral adaptation framework that partitions the leading singular directions int...

[View on arXiv](http://arxiv.org/abs/2612.10917v1) | [PDF](https://arxiv.org/pdf/2612.10917v1)

---

### [Hybrid Quantum--Classical Proximal Policy Optimization with Variational Quantum Circuits](http://arxiv.org/abs/2612.02991v1)
**Authors:** Sheng-Chieh Tseng, Samuel Yen-Chi Chen, Ying-Jer Kao  
**Published:** 2026-12-02  
**Updated:** 2026-12-02  
**Categories:** quant-ph, cs.LG  

**Abstract:** Variational quantum algorithms (VQAs) provide a promising route for leveraging noisy intermediate-scale quantum (NISQ) devices and quantum simulators in machine learning. In this work, we propose an end-to-end hybrid quantum--classical reinforcement learning (RL) architecture in which a variational quantum circuit (VQC) replaces the conventional deep neural network feature extractor. Using amplitu...

[View on arXiv](http://arxiv.org/abs/2612.02991v1) | [PDF](https://arxiv.org/pdf/2612.02991v1)

---

### [Thermal Envelopes for Quantum Fisher Information:Static-Correlator Bounds and Thermodynamic-Limit Witness Ceilings](http://arxiv.org/abs/2612.10986v1)
**Authors:** Simin Huo  
**Published:** 2026-12-07  
**Updated:** 2026-12-07  
**Categories:** quant-ph, cs.SC  

**Abstract:** We establish an exact moment-problem refinement of the Falk--Bruch and Frérot--Roscilde inequalities, deriving closed-form two-sided envelopes for the thermal quantum Fisher information (QFI) $\mathcal{F}_Q(ρ_β,A)$ from thermal variance $\mathrm{Var}_β(A)$, Kubo--Mori--Bogoliubov susceptibility $χ_A$, and double commutator $\langle[A,[H,A]]\rangle_β$. The concave upper envelopes $vF(s)$, $vG(z)$, ...

[View on arXiv](http://arxiv.org/abs/2612.10986v1) | [PDF](https://arxiv.org/pdf/2612.10986v1)

---

### [A Frequency-Learning Interpolation-Based Coordinate Descent Method to Optimize Parameterized Quantum Circuits on Quantum Hardware](http://arxiv.org/abs/2611.29019v2)
**Authors:** Jack Mandell, Adam Leicester, Zixu Wang et al.  
**Published:** 2026-11-21  
**Updated:** 2026-12-06  
**Categories:** quant-ph  

**Abstract:** Structure-aware optimizers have been the focus of recent study for the optimization of parameters in variational quantum circuits. Many of these optimizers follow a coordinate-based paradigm, making single parameter updates by using classical approximations to the cost function generated from quantum sampling. However, the performance of structure-aware optimizers on real quantum hardware at large...

[View on arXiv](http://arxiv.org/abs/2611.29019v2) | [PDF](https://arxiv.org/pdf/2611.29019v2)

---

### [Finite-mode approximation of the regional quantum Fisher information in the Rindler wedge](http://arxiv.org/abs/2612.10065v1)
**Authors:** Leonardo A. M. Souza  
**Published:** 2026-12-06  
**Updated:** 2026-12-06  
**Categories:** quant-ph, hep-th, math-ph  

**Abstract:** How many field modes does an observer confined to a spacetime region need in order to reach the ultimate precision allowed by quantum field theory? Precision limits in relativistic quantum metrology are usually computed for one or a few modes, while the relevant benchmark is the regional quantum Fisher information, recently defined on the local algebra of the region, which is of type III and is no...

[View on arXiv](http://arxiv.org/abs/2612.10065v1) | [PDF](https://arxiv.org/pdf/2612.10065v1)

---

### [Learning What to Measure: Cost-Aware RL-Guided Readout Selection for Hybrid Quantum Neural Networks](http://arxiv.org/abs/2612.09774v1)
**Authors:** Saim Rehman, Nouhaila Innan, Muhammad Shafique  
**Published:** 2026-12-06  
**Updated:** 2026-12-06  
**Categories:** quant-ph, cs.LG  

**Abstract:** Hybrid quantum neural networks (HQNNs) commonly use fixed Pauli-$Z$ readouts, although the measured observables determine which quantum-state properties are supplied to the classical prediction head. We formulate readout selection as a cost-aware sequential design problem. A reinforcement learning approach based on a deep Q-network constructs a readout through masked addition, removal, and termina...

[View on arXiv](http://arxiv.org/abs/2612.09774v1) | [PDF](https://arxiv.org/pdf/2612.09774v1)

---

### [Shots Are Not Enough: Mask Coverage and Shot Precision in Adversarial Evaluation of Stochastic Quantum Neural Networks](http://arxiv.org/abs/2612.04756v1)
**Authors:** Pablo Rivas  
**Published:** 2026-12-03  
**Updated:** 2026-12-03  
**Categories:** cs.LG, cs.CR, quant-ph  

**Abstract:** Stochastic quantum neural networks (QNNs) couple finite circuit measurements with random gate masks, so adversarial evaluation must resolve both measurement precision and stochastic-support coverage. We study this interaction in a frozen five-seed ideal-circuit evaluation spanning two datasets, two QNN architectures, three budgets ($B\in\{128,512,2048\}$), and three mask--shot allocations. Larger ...

[View on arXiv](http://arxiv.org/abs/2612.04756v1) | [PDF](https://arxiv.org/pdf/2612.04756v1)

---

### [Noise-Resilient Entanglement Detection via Adaptive-Purity Mutually Unbiased Measurements and Continuous-Variable Quantum Neural Networks](http://arxiv.org/abs/2612.08366v1)
**Authors:** Mahdi Salehi  
**Published:** 2026-12-04  
**Updated:** 2026-12-04  
**Categories:** quant-ph  

**Abstract:** Certifying entanglement in high-dimensional quantum systems without full state tomography remains difficult on noisy hardware. Hybrid continuous-variable quantum neural networks (CV-QNNs) can learn nonlinear entanglement classifiers from finite-shot statistics, but prior formulations assume abstract informationally complete (IC) projective readouts and degrade rapidly under photon loss. Here we re...

[View on arXiv](http://arxiv.org/abs/2612.08366v1) | [PDF](https://arxiv.org/pdf/2612.08366v1)

---

### [Efficient pretty good measurements](http://arxiv.org/abs/2612.07952v1)
**Authors:** Maxwell West, Vladyslav Visnevskyi, Dmitry Grinko et al.  
**Published:** 2026-12-04  
**Updated:** 2026-12-04  
**Categories:** quant-ph  

**Abstract:** Optimally discriminating elements of a known set of states is a central problem in quantum information theory. When the target set of states is uniformly distributed over the orbit of a compact group acting on a reference state, the so-called pretty good measurement (PGM) is sample-complexity optimal for this task. Unfortunately, it is not known how to efficiently implement the PGM in general, nor...

[View on arXiv](http://arxiv.org/abs/2612.07952v1) | [PDF](https://arxiv.org/pdf/2612.07952v1)

---

### [Is training worth it? Matched-budget search over untrained circuits as a baseline for sparse dictionary learning with parameterized quantum-circuit atoms](http://arxiv.org/abs/2612.06036v1)
**Authors:** Ashley Stewart Morgan  
**Published:** 2026-12-03  
**Updated:** 2026-12-03  
**Categories:** quant-ph  

**Abstract:** Variational quantum models are usually judged by whether training improves them, but a sharper test is whether training beats the cheapest alternative that uses the same quantum resources: drawing many untrained circuits and keeping the best one by a locally measurable cost. We apply this test to sparse dictionary learning whose atoms are shallow parameterized quantum circuits, trained with overla...

[View on arXiv](http://arxiv.org/abs/2612.06036v1) | [PDF](https://arxiv.org/pdf/2612.06036v1)

---

### [Machine learning for polarisation tagging of hadronic boosted bosons: a community roadmap](http://arxiv.org/abs/2612.04515v1)
**Authors:** Tom Allene, Erik Bachmann, Marco Baioletti et al.  
**Published:** 2026-12-02  
**Updated:** 2026-12-02  
**Categories:** hep-ph, hep-ex  

**Abstract:** While the experimental extraction of electroweak (EW) boson polarisation from LHC data is currently carried out through leptonic decays, statistically limited analyses will largely benefit from including hadronic decays of W and Z bosons in boosted kinematic topologies. In this review, we summarise the current state of the art of the theoretical, experimental, and analysis tool developments in the...

[View on arXiv](http://arxiv.org/abs/2612.04515v1) | [PDF](https://arxiv.org/pdf/2612.04515v1)

---

### [Towards Real-World Solutions: QSVM with NSGA-II Feature Map Search for Imbalanced Classification](http://arxiv.org/abs/2612.07788v1)
**Authors:** Jay Patel, Yaqi Han, Erin Li et al.  
**Published:** 2026-12-04  
**Updated:** 2026-12-04  
**Categories:** quant-ph  

**Abstract:** We assess whether quantum models can be a practical choice for imbalanced datasets where good minority class performance is required. The proposed pipeline uses a multi-objective genetic search (NSGA-II) to discover compact feature maps under fixed qubit and depth budgets and pre-computes Gram matrices on GPU for efficiency. We compare against classical baselines on a financial dataset and measure...

[View on arXiv](http://arxiv.org/abs/2612.07788v1) | [PDF](https://arxiv.org/pdf/2612.07788v1)

---

### [Feature-map architecture, kernel concentration and benchmarking practice for quantum kernels on breast cancer data](http://arxiv.org/abs/2611.32942v2)
**Authors:** Rana Saad, Achraf Toufah, Moulay Youssef El Hafidi  
**Published:** 2026-11-24  
**Updated:** 2026-12-03  
**Categories:** quant-ph, cs.LG  

**Abstract:** Quantum kernel methods are a promising route for learning from small clinical datasets, but their performance depends on circuit architecture and on how benchmarks are designed. We study 8-qubit fidelity kernels on breast cancer data, all evaluated by exact classical statevector simulation, on three benchmarks: Wisconsin Diagnostic Breast Cancer (WDBC), 1,200 simulated M-SYNTH mammogram patches in...

[View on arXiv](http://arxiv.org/abs/2611.32942v2) | [PDF](https://arxiv.org/pdf/2611.32942v2)

---

### [Wielding Quantum Circuits](http://arxiv.org/abs/2612.08764v1)
**Authors:** Noé Delorme  
**Published:** 2026-12-05  
**Updated:** 2026-12-05  
**Categories:** quant-ph, cs.LO  

**Abstract:** From algorithm design to compilation, quantum circuits play a central role throughout quantum computing, offering a natural and universal language for describing how information is processed through elementary gates. This thesis builds on a recently introduced complete axiomatization of quantum circuits, that is, a set of axioms from which every valid equivalence between quantum circuits can be de...

[View on arXiv](http://arxiv.org/abs/2612.08764v1) | [PDF](https://arxiv.org/pdf/2612.08764v1)

---

### [Probing SU($N$) Correlations through Lie-Algebraic Noise Spectroscopy](http://arxiv.org/abs/2612.05827v1)
**Authors:** I. K. Kominis  
**Published:** 2026-12-03  
**Updated:** 2026-12-03  
**Categories:** quant-ph, physics.atom-ph  

**Abstract:** A conserved collective observable seems blind to the interaction that conserves it. Yet in alkali vapors, spin-exchange collisions conserving the total spin shape its noise by moving spin between oppositely precessing hyperfine manifolds. We generalize this mechanism to Lie algebras, turning the noise of conserved charges into a spectrometer of interactions and correlations. For SU($N\ge3$), antis...

[View on arXiv](http://arxiv.org/abs/2612.05827v1) | [PDF](https://arxiv.org/pdf/2612.05827v1)

---

### [Long-time variational quantum simulation](http://arxiv.org/abs/2612.08381v1)
**Authors:** André J. Ferreira-Martins, Thiago O. Maciel, Renato M. S. Farias et al.  
**Published:** 2026-12-04  
**Updated:** 2026-12-04  
**Categories:** quant-ph  

**Abstract:** Several interesting phenomena in many-body quantum systems occur on long time scales, and designing quantum and classical algorithms that accurately capture them remains a challenge. In this work, we present a variational, real-time simulation algorithm using a fully expressive state-preparation circuit as ansatz. We exploit its closed-form, diagonal metric on the hypersphere of state amplitudes t...

[View on arXiv](http://arxiv.org/abs/2612.08381v1) | [PDF](https://arxiv.org/pdf/2612.08381v1)

---

### [Sampling from Pauli Representations of Quantum States](http://arxiv.org/abs/2612.06260v1)
**Authors:** Michele Minervini, Josh Goldman, Mark M. Wilde et al.  
**Published:** 2026-12-03  
**Updated:** 2026-12-03  
**Categories:** quant-ph, physics.comp-ph  

**Abstract:** Sampling the results of quantum-mechanical experiments comes naturally to quantum computers and is believed to be hard for classical computers, making it a popular route toward quantum advantage. This raises the question of when a simplified classical representation of the quantum state can still produce accurate samples. Here we present an autoregressive algorithm that samples from the Pauli expe...

[View on arXiv](http://arxiv.org/abs/2612.06260v1) | [PDF](https://arxiv.org/pdf/2612.06260v1)

---

### [Exploiting system geometry and spatial Markovianity to simulate quantum circuits](http://arxiv.org/abs/2612.06180v1)
**Authors:** Manuel S. Rudolph, Zoë Holmes  
**Published:** 2026-12-03  
**Updated:** 2026-12-03  
**Categories:** quant-ph, physics.comp-ph  

**Abstract:** Quantum systems are generally hard to simulate, but physical structure can make them tractable. Low entanglement and low magic provide two familiar routes to efficient simulation but are not the only options. Here we exploit spatial Markovianity, the ability to predict missing correlations from nearby reduced density matrices, as a complementary resource. Our Markov cover methods evolve reduced st...

[View on arXiv](http://arxiv.org/abs/2612.06180v1) | [PDF](https://arxiv.org/pdf/2612.06180v1)

---

---

## Search Configuration

**Queries:**
- ti:"quantum circuit" AND (ti:fourier OR ti:frequency OR ti:spectral OR abs:expressivity)
- (ti:"barren plateau" OR ti:"loss landscape" OR ti:"near-zero initialization") AND quantum
- (ti:"dynamical Lie" OR ti:"Lie algebra" OR ti:"quantum Fisher" OR ti:overparameterization) AND quantum
- (ti:"data re-uploading" OR ti:"data encoding" OR ti:"feature map") AND (quantum OR qubit)
- (ti:"variational quantum" OR ti:"quantum neural network" OR ti:"parameterized quantum") AND (machine learning OR trainability OR expressivity)
- (ti:"variational quantum eigensolver" OR ti:VQE OR ti:"transverse field Ising") AND (barren OR landscape OR layer)

**Tracked Authors:** Maria Schuld, Zoe Holmes, Marco Cerezo, Martin Larocca, Elies Gil-Fuster, Adrian Perez-Salinas, Johannes Jakob Meyer, Frederic Sauvage, Lennart Bittel, Michael Spannowsky, Vishal S. Ngairangbam, Hela Mhiri, Jonas Landmann

**Categories:** quant-ph, cs.LG, cs.AI, stat.ML
**Lookback Period:** 7 days
