# arXiv Daily Digest - 2026-12-22

**Search Period:** Last 7 days  
**Papers Found:** 11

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


### [From Barren Plateaus to SPSA Optimization in Variational Quantum Eigensolvers](http://arxiv.org/abs/2608.09810v3)
**Authors:** Zhen Qin  
**Published:** 2026-08-10  
**Updated:** 2026-12-15  
**Categories:** quant-ph, math.OC  

**Abstract:** The barren plateau (BP) phenomenon poses a fundamental challenge to the trainability of variational quantum eigensolvers by causing exponentially vanishing gradients as the system size increases. While extensive studies have investigated the geometric origins of BP, its impact on the optimization dynamics and complexity of practical algorithms under finite-shot measurements has received comparativ...

[View on arXiv](http://arxiv.org/abs/2608.09810v3) | [PDF](https://arxiv.org/pdf/2608.09810v3)

---

### [Improving Shot Efficiency of a Perceptron-inspired Quantum Neural Network](http://arxiv.org/abs/2612.26842v1)
**Authors:** Emiliano Tolotti, Sebastian Nagies, Enrico Blanzieri  
**Published:** 2026-12-16  
**Updated:** 2026-12-16  
**Categories:** quant-ph, cs.LG  

**Abstract:** The output of a quantum neural network (QNN) is typically an expectation value estimated from a finite number of measurement repetitions, or shots, making the required shot count a central practical cost. How this cost depends on the architecture has received far less attention than expressivity or trainability. We study it for perceptron-like QNNs that use the SWAP test to measure the similarity ...

[View on arXiv](http://arxiv.org/abs/2612.26842v1) | [PDF](https://arxiv.org/pdf/2612.26842v1)

---

### [Approximate quantum Fourier transform with linear gate complexity](http://arxiv.org/abs/2612.35432v1)
**Authors:** Antonio A. Mele, Jens Eisert, Lennart Bittel  
**Published:** 2026-12-21  
**Updated:** 2026-12-21  
**Categories:** quant-ph, cs.DS  

**Abstract:** The quantum Fourier transform is a ubiquitous subroutine in quantum algorithms, yet the optimal gate complexity of approximating it has remained unknown. Here we give an adaptive circuit that approximates the $n$-qubit quantum Fourier transform to any fixed inverse-polynomial accuracy in diamond norm using $Θ(n)$ elementary quantum operations, which is asymptotically optimal. The algorithm has nea...

[View on arXiv](http://arxiv.org/abs/2612.35432v1) | [PDF](https://arxiv.org/pdf/2612.35432v1)

---

### [QTN-RQNN: Quantum Tensor Network-Based Recurrent Quantum Neural Network](http://arxiv.org/abs/2610.13694v2)
**Authors:** Amit S. Patel, Himanshu R. Patel, Bikash K. Behera et al.  
**Published:** 2026-10-09  
**Updated:** 2026-12-18  
**Categories:** quant-ph  

**Abstract:** Resource constraints and imperfect quantum operations remain major challenges for quantum machine learning (QML), particularly in classification tasks involving imbalanced and heterogeneous data. This work proposes QTN-RQNN, a Quantum Tensor Network-Based Recurrent Quantum Neural Network that integrates tensor-network-inspired nearest-neighbor interactions with recurrent quantum information proces...

[View on arXiv](http://arxiv.org/abs/2610.13694v2) | [PDF](https://arxiv.org/pdf/2610.13694v2)

---

### [Virtually transparent: a quantum computing framework for tunnelling of the third kind](http://arxiv.org/abs/2612.31227v1)
**Authors:** Steven Abel, Michael Spannowsky, Simon Williams  
**Published:** 2026-12-18  
**Updated:** 2026-12-18  
**Categories:** hep-ph, hep-th, quant-ph  

**Abstract:** Tunnelling of the third kind, that is barrier penetration by conversion to a virtual freely-propagating species, is a relativistic field-theoretic effect with no equivalent in single-particle quantum mechanics. We present a quantum-computing framework for simulating this phenomenon non-perturbatively for a scalar Yukawa theory, which we implement using tensor-networks. As it is a process that is c...

[View on arXiv](http://arxiv.org/abs/2612.31227v1) | [PDF](https://arxiv.org/pdf/2612.31227v1)

---

### [False vacuum decay near a tricritical point on quantum hardware](http://arxiv.org/abs/2612.29370v1)
**Authors:** Joana Fraxanet, James Ingoldby, Michael Spannowsky et al.  
**Published:** 2026-12-17  
**Updated:** 2026-12-17  
**Categories:** quant-ph, hep-lat  

**Abstract:** False-vacuum decay is a paradigmatic non-perturbative phenomenon whose real-time dynamics remain challenging to simulate classically. Quantum computers offer a promising alternative, but resolving these dynamics on noisy hardware requires careful validation. The O'Brien-Fendley spin chain provides a controlled setting to test semiclassical predictions and assess the capabilities of present-day qua...

[View on arXiv](http://arxiv.org/abs/2612.29370v1) | [PDF](https://arxiv.org/pdf/2612.29370v1)

---

### [Soft Parton Showers as Open Quantum Systems with a Growing Tensor Network](http://arxiv.org/abs/2612.35011v1)
**Authors:** Simon Plätzer, Michael Spannowsky, Simon Williams  
**Published:** 2026-12-21  
**Updated:** 2026-12-21  
**Categories:** hep-ph, quant-ph  

**Abstract:** Predictions for collider observables dominated by large-angle soft gluon emission require evolution at the amplitude level, which governs density operators in colour space instead of classical probabilities. We show how averaging over shower histories yields a Lindblad equation for the colour density at leading soft accuracy. We represent the colour amplitude along each history by a tensor network...

[View on arXiv](http://arxiv.org/abs/2612.35011v1) | [PDF](https://arxiv.org/pdf/2612.35011v1)

---

### [The Cost of Nonlinearity in Fault-Tolerant Quantum Neural Networks](http://arxiv.org/abs/2612.14542v3)
**Authors:** Mejbah Ahammad, Tashin Islam, Md. Saef Ullah Miah et al.  
**Published:** 2026-12-09  
**Updated:** 2026-12-18  
**Categories:** cs.ET, cs.LG, quant-ph  

**Abstract:** Running a neural network coherently, as the oracle of Grover search or amplitude estimation, requires every activation to be a reversible Clifford+$T$ circuit. We ask how much of the cost of coherent inference the nonlinearity takes, and answer with verified circuits. A precision-adaptive compiler chooses, for a target error, the cheapest circuit in its search space among hard activations, two dya...

[View on arXiv](http://arxiv.org/abs/2612.14542v3) | [PDF](https://arxiv.org/pdf/2612.14542v3)

---

### [Symmetry without inverses: sharing a quantum weight in equivariant quantum neural networks](http://arxiv.org/abs/2612.30114v1)
**Authors:** Quoc Chuong Nguyen  
**Published:** 2026-12-18  
**Updated:** 2026-12-18  
**Categories:** quant-ph, cs.CC, cs.LG  

**Abstract:** Weight sharing and equivariance organize many neural networks: one set of parameters is reused at many places, and each layer commutes with a symmetry of the task. We study both principles when the shared weight is a quantum state available in a single copy and the symmetry is dephasing, which has no inverse. First, reuse makes a quantum weight classical: for devices with arbitrary quantum memory ...

[View on arXiv](http://arxiv.org/abs/2612.30114v1) | [PDF](https://arxiv.org/pdf/2612.30114v1)

---

### [Coherent-core simulation of interacting fermionic dynamics](http://arxiv.org/abs/2612.29058v1)
**Authors:** Pablo Bermejo, M. Cerezo  
**Published:** 2026-12-17  
**Updated:** 2026-12-17  
**Categories:** quant-ph, cond-mat.mtrl-sci, cond-mat.str-el  

**Abstract:** We use our coherent-core simulation (CCS) framework to simulate the dynamics of one- and two-dimensional Fermi-Hubbard models studied on IBM and Google's Willow quantum processors, respectively, with up to 120 qubits. Rather than evolving the entire lattice, we exploit its geometry and the conservation of particle number to perform calculations on different coherent subsystems and combine their pr...

[View on arXiv](http://arxiv.org/abs/2612.29058v1) | [PDF](https://arxiv.org/pdf/2612.29058v1)

---

### [Brickwork circuits are approximate unitary 2-designs in logarithmic depth](http://arxiv.org/abs/2612.34759v1)
**Authors:** Slimane Thabet, Yanting Teng, Ricard Puig et al.  
**Published:** 2026-12-21  
**Updated:** 2026-12-21  
**Categories:** quant-ph  

**Abstract:** The convergence of random quantum circuits to the Haar measure has been studied extensively in quantum information theory. In particular, there has been growing interest in constructing approximate unitary $t$-designs in sublinear depth with relative error guarantees. For standard random circuit architectures such as brickwork circuits, it has remained open whether sublinear depth suffices. Bounds...

[View on arXiv](http://arxiv.org/abs/2612.34759v1) | [PDF](https://arxiv.org/pdf/2612.34759v1)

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
