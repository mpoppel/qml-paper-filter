# arXiv Daily Digest - 2026-12-11

**Search Period:** Last 7 days  
**Papers Found:** 14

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


### [Variational Quantum Programs with Open Clocks](http://arxiv.org/abs/2610.40988v2)
**Authors:** Javaria Ghafoor, Amr Sabry  
**Published:** 2026-10-29  
**Updated:** 2026-12-09  
**Categories:** quant-ph  

**Abstract:** Variational quantum algorithms leave the durations of Hamiltonian evolutions open for a classical optimizer to set. The Hamilton quantum programming language writes programs as such evolutions, but fixes every duration as an exact dyadic time. We present VHamilton, a minimal extension of Hamilton in which durations can be left as open clocks: one program denotes a family of Hamiltonian trajectorie...

[View on arXiv](http://arxiv.org/abs/2610.40988v2) | [PDF](https://arxiv.org/pdf/2610.40988v2)

---

### [Quantum Spectral Adapter: Parameter-Efficient Fine-Tuning of Large Language Models via Spectral-Block Parameterized Quantum Circuits](http://arxiv.org/abs/2612.10917v1)
**Authors:** Zhaoqun Sun, Ningyi Xie, Jinshan Zhang et al.  
**Published:** 2026-12-07  
**Updated:** 2026-12-07  
**Categories:** quant-ph, cs.LG  

**Abstract:** Spectral parameter-efficient fine-tuning exploits the spectral structure of pretrained weights to guide task-specific updates, enabling more effective use of a limited trainable parameter budget. However, broader spectral coverage increases the parameter cost of joint dense transformations. We introduce a multi-block spectral adaptation framework that partitions the leading singular directions int...

[View on arXiv](http://arxiv.org/abs/2612.10917v1) | [PDF](https://arxiv.org/pdf/2612.10917v1)

---

### [Attainable Quantum Fisher Information for the Aharonov-Bohm Phase](http://arxiv.org/abs/2612.12228v1)
**Authors:** Wangjun Lu, Qing Yu  
**Published:** 2026-12-08  
**Updated:** 2026-12-08  
**Categories:** quant-ph  

**Abstract:** In this paper, we study the gauge decomposition of the quantum Fisher information (QFI) for the Aharonov--Bohm (AB) phase. We prove that, for an open (non-closed) probe path around a magnetic-flux-carrying solenoid, the QFI for the flux separates into a gauge-invariant source contribution, arising from the electron's backreaction on the source through virtual-photon exchange, and a gauge-redundant...

[View on arXiv](http://arxiv.org/abs/2612.12228v1) | [PDF](https://arxiv.org/pdf/2612.12228v1)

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

### [Variational Quantum Algorithms for Fluid Dynamic Problems with Unstructured Dense Operators and Efficient Upwind Schemes](http://arxiv.org/abs/2612.13489v1)
**Authors:** Sergio Bengoechea, Paul Over, Alexios A. Michailidis et al.  
**Published:** 2026-12-08  
**Updated:** 2026-12-08  
**Categories:** quant-ph, physics.flu-dyn  

**Abstract:** This article presents variational quantum algorithms for prototypical linear and nonlinear problems of computational fluid dynamics. For the linear case, a Hadamard-test-based protocol is applied to analyze the inviscid flow around an airfoil, modeled by the classical panel method. The framework is further extended to solve the nonlinear Burgers' equation using semi-implicit time integration. Spur...

[View on arXiv](http://arxiv.org/abs/2612.13489v1) | [PDF](https://arxiv.org/pdf/2612.13489v1)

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

### [The Cost of Nonlinearity in Fault-Tolerant Quantum Neural Networks](http://arxiv.org/abs/2612.14542v1)
**Authors:** Mejbah Ahammad, Tashin Islam, Md. Saef Ullah Miah et al.  
**Published:** 2026-12-09  
**Updated:** 2026-12-09  
**Categories:** cs.ET, cs.LG, quant-ph  

**Abstract:** Running a neural network coherently, for example as the oracle of Grover search or amplitude estimation, requires every activation to be a reversible Clifford+T circuit. We give a precision-adaptive compiler that returns the cheapest such circuit for a target error, built around two dyadic piecewise-linear families (adder-free DPWL-0 and slope-multiplexed DPWL-SM), and a symbolic simulator that pr...

[View on arXiv](http://arxiv.org/abs/2612.14542v1) | [PDF](https://arxiv.org/pdf/2612.14542v1)

---

### [Towards Real-World Solutions: QSVM with NSGA-II Feature Map Search for Imbalanced Classification](http://arxiv.org/abs/2612.07788v1)
**Authors:** Jay Patel, Yaqi Han, Erin Li et al.  
**Published:** 2026-12-04  
**Updated:** 2026-12-04  
**Categories:** quant-ph  

**Abstract:** We assess whether quantum models can be a practical choice for imbalanced datasets where good minority class performance is required. The proposed pipeline uses a multi-objective genetic search (NSGA-II) to discover compact feature maps under fixed qubit and depth budgets and pre-computes Gram matrices on GPU for efficiency. We compare against classical baselines on a financial dataset and measure...

[View on arXiv](http://arxiv.org/abs/2612.07788v1) | [PDF](https://arxiv.org/pdf/2612.07788v1)

---

### [Wielding Quantum Circuits](http://arxiv.org/abs/2612.08764v1)
**Authors:** Noé Delorme  
**Published:** 2026-12-05  
**Updated:** 2026-12-05  
**Categories:** quant-ph, cs.LO  

**Abstract:** From algorithm design to compilation, quantum circuits play a central role throughout quantum computing, offering a natural and universal language for describing how information is processed through elementary gates. This thesis builds on a recently introduced complete axiomatization of quantum circuits, that is, a set of axioms from which every valid equivalence between quantum circuits can be de...

[View on arXiv](http://arxiv.org/abs/2612.08764v1) | [PDF](https://arxiv.org/pdf/2612.08764v1)

---

### [Long-time variational quantum simulation](http://arxiv.org/abs/2612.08381v1)
**Authors:** André J. Ferreira-Martins, Thiago O. Maciel, Renato M. S. Farias et al.  
**Published:** 2026-12-04  
**Updated:** 2026-12-04  
**Categories:** quant-ph  

**Abstract:** Several interesting phenomena in many-body quantum systems occur on long time scales, and designing quantum and classical algorithms that accurately capture them remains a challenge. In this work, we present a variational, real-time simulation algorithm using a fully expressive state-preparation circuit as ansatz. We exploit its closed-form, diagonal metric on the hypersphere of state amplitudes t...

[View on arXiv](http://arxiv.org/abs/2612.08381v1) | [PDF](https://arxiv.org/pdf/2612.08381v1)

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
