# arXiv Daily Digest - 2026-12-03

**Search Period:** Last 7 days  
**Papers Found:** 9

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

### [Classical Regularization in Variational Quantum Eigensolvers: from Noiseless Landscapes to Realistic Noise](http://arxiv.org/abs/2612.01779v1)
**Authors:** Yury Chernyak, Ijaz Ahamed Mohammad, Martin Plesch  
**Published:** 2026-12-01  
**Updated:** 2026-12-01  
**Categories:** quant-ph  

**Abstract:** The variational quantum eigensolver (VQE) couples a parameterized quantum circuit to a classical optimizer, and its practical performance is limited as much by the fragility of that classical optimization (barren plateaus, ill-conditioned landscapes, sensitivity to initialization) as by the hardware itself. We investigate a purely classical remedy: augmenting the VQE objective with a quadratic pen...

[View on arXiv](http://arxiv.org/abs/2612.01779v1) | [PDF](https://arxiv.org/pdf/2612.01779v1)

---

### [Hybrid Quantum--Classical Proximal Policy Optimization with Variational Quantum Circuits](http://arxiv.org/abs/2612.02991v1)
**Authors:** Sheng-Chieh Tseng, Samuel Yen-Chi Chen, Ying-Jer Kao  
**Published:** 2026-12-02  
**Updated:** 2026-12-02  
**Categories:** quant-ph, cs.LG  

**Abstract:** Variational quantum algorithms (VQAs) provide a promising route for leveraging noisy intermediate-scale quantum (NISQ) devices and quantum simulators in machine learning. In this work, we propose an end-to-end hybrid quantum--classical reinforcement learning (RL) architecture in which a variational quantum circuit (VQC) replaces the conventional deep neural network feature extractor. Using amplitu...

[View on arXiv](http://arxiv.org/abs/2612.02991v1) | [PDF](https://arxiv.org/pdf/2612.02991v1)

---

### [Quantum Fisher Information as the Speed Limit for Multipartite Entanglement](http://arxiv.org/abs/2609.31853v2)
**Authors:** Zain H. Saleem, Da-Wei Luo, Anjala M. Babu et al.  
**Published:** 2026-09-25  
**Updated:** 2026-12-01  
**Categories:** quant-ph  

**Abstract:** We derive a universal upper bound on the speed of multipartite entanglement generation. For arbitrary differentiable pure multipartite states undergoing parameter-dependent evolution, we prove that the rate of change of generalized concurrence is bounded by the square root of the quantum Fisher information (QFI). The proof follows directly from the symmetric logarithmic derivative formalism, revea...

[View on arXiv](http://arxiv.org/abs/2609.31853v2) | [PDF](https://arxiv.org/pdf/2609.31853v2)

---

### [Bridging the generator gap: weight-space repair of neural networks for jet tagging with Fisher steering](http://arxiv.org/abs/2612.00181v1)
**Authors:** Aritra Bal, Markus Klute, Michael Spannowsky  
**Published:** 2026-11-30  
**Updated:** 2026-11-30  
**Categories:** hep-ph, cs.LG  

**Abstract:** At the Large Hadron Collider, the separation of quark-enriched signals, such as those produced by vector boson fusion, from gluon-rich QCD backgrounds is important for many analyses. Machine learning taggers for this task are typically trained on simulated samples from Monte-Carlo event generators, which often differ in how they model quark and gluon jets. A neural network trained on one generator...

[View on arXiv](http://arxiv.org/abs/2612.00181v1) | [PDF](https://arxiv.org/pdf/2612.00181v1)

---

### [Post-training weight repair for simulation-based inference](http://arxiv.org/abs/2611.41264v1)
**Authors:** Benedikt Maier, Michael Spannowsky  
**Published:** 2026-11-30  
**Updated:** 2026-11-30  
**Categories:** hep-ex  

**Abstract:** Neural networks trained on simulated events can estimate likelihood ratios when likelihoods cannot be evaluated directly. This approach to simulation-based inference can require large, computationally expensive training samples. Even a small error that repeatedly favours one parameter value can shift the best fit when many events are combined. Inspired by recent advances in LLM-driven weight space...

[View on arXiv](http://arxiv.org/abs/2611.41264v1) | [PDF](https://arxiv.org/pdf/2611.41264v1)

---

### [A Hybrid Deep Learning and Variational Quantum Circuit Approach for TREC Question Classification](http://arxiv.org/abs/2611.37051v1)
**Authors:** SK Saif Ibna Ezhar Arko, Zijia Zhao, Maha A. Metawei  
**Published:** 2026-11-27  
**Updated:** 2026-11-27  
**Categories:** quant-ph, cs.LG  

**Abstract:** We investigate the feasibility and computational cost of a hybrid quantum-classical pipeline combining a convolutional neural network (CNN) with a variational quantum circuit (VQC) for binary classification of description (DESC) and human (HUM) questions in the TREC dataset. Trainable word embeddings and convolutional layers extract features, which are projected onto four rotation angles and proce...

[View on arXiv](http://arxiv.org/abs/2611.37051v1) | [PDF](https://arxiv.org/pdf/2611.37051v1)

---

### [Train classically, deploy classically: spoofing quantum generative modeling?](http://arxiv.org/abs/2612.00529v1)
**Authors:** Giulio Crognaletti, Joachim Favre, Mattia Robbiano et al.  
**Published:** 2026-11-30  
**Updated:** 2026-11-30  
**Categories:** quant-ph, cs.LG  

**Abstract:** "Train classically, deploy quantumly" generative modeling promises the best of both worlds by combining efficient classical training at scale with classically hard quantum sampling. Recent works have reported large, classically trained quantum generative models while arguing that quantum hardware is still needed to sample from them. Here we develop classical samplers to spoof these models. We prod...

[View on arXiv](http://arxiv.org/abs/2612.00529v1) | [PDF](https://arxiv.org/pdf/2612.00529v1)

---

### [Nested resource theories of entanglement and fermionic non-gaussianity](http://arxiv.org/abs/2612.02613v1)
**Authors:** N. Gigena, N. L. Diaz, Federico Petrovich et al.  
**Published:** 2026-12-01  
**Updated:** 2026-12-01  
**Categories:** quant-ph  

**Abstract:** The resource theory of entanglement (${\rm ET}$) and those for fermionic non-Gaussianity, both at fixed particle number (${\rm FPNG}$) and without this restriction (${\rm NG}$), are generally treated as distinct. Here we show that every invertible local operation in ${\rm ET}$ can be realized as a branch of an ${\rm FPNG}$ instrument, implying that each entanglement interconvertibility class is co...

[View on arXiv](http://arxiv.org/abs/2612.02613v1) | [PDF](https://arxiv.org/pdf/2612.02613v1)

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
