# Design and Simulation of Zero-Player Games

## Abstract

A zero-player game begins with a rule and an initial state. After that, the system proceeds without further moves from a player. Conway’s *Game of Life* made this idea famous: four short local rules generate still lifes, oscillators, moving gliders, and unexpectedly elaborate constructions. The larger research question is how much organized behavior can arise from a fixed, simple update law—and how to find interesting behavior when the space of possible laws and initial states is enormous.

This report follows that question from the origins of cellular automata through artificial-life research and continuous cellular automata. It explains why Lenia was chosen as the simulation substrate, derives its update mechanism, and describes extensions that made automated discovery possible. It ends with this project’s search machine: a three-channel Lenia implementation, text-guided and diversity-guided searches, numerical screening, and perturbation tests. The strongest recorded result is seven persistent, localized, active computational patterns that passed the project’s robustness criteria. That is evidence of **artificial-life-like dynamics in a simulation**, not evidence of biological life or the discovery of new species.

## 1. What is a zero-player game?

Ordinary games have players who choose actions during play. In a zero-player game, the relevant choice happens before play: select an initial state (S_0) and a transition rule (F). The subsequent trajectory is determined by repeated application of that rule:

\[
S_0 \longrightarrow S_1=F(S_0) \longrightarrow S_2=F(S_1) \longrightarrow \cdots
\]

The name *game* emphasizes that the system is constructed and explored; it does not imply that it has goals or intentions. A researcher can still intervene by changing the initial state, the rule, or the environment between runs. In each run, however, the state evolves without a player selecting the next move. Conway’s *Game of Life* is the best-known example, though “zero-player” describes a mode of operation rather than one particular mathematical model. [Gardner’s 1970 introduction](https://www.scientificamerican.com/article/mathematical-games-1970-10/) called Life a solitaire game; its evolution follows from the chosen starting arrangement.

A cellular automaton supplies a particularly clear substrate for such a game. Space is divided into cells. Each cell has a state. At each update, the state is recomputed from a specified neighborhood. The same rule is applied across the world. This makes it possible to ask a sharp question: **What complex behavior can emerge when every part obeys the same local law?**

### Conway’s Life as the reference example

Conway’s Life uses a square grid with binary cells, dead or alive. For each cell, count its eight neighbors. A live cell survives with two or three live neighbors; a dead cell is born with exactly three; every other cell is dead in the next generation. All cells update simultaneously. These rules are commonly abbreviated **B3/S23**. Gardner’s [original article](https://www.scientificamerican.com/article/mathematical-games-1970-10/) presented the rule and early patterns.

A small seed may disappear, settle into a static form, oscillate, travel as a *glider*, or interact with other patterns. The **Gosper glider gun**, found soon after Life’s publication, repeatedly emits gliders and showed that a finite initial pattern could produce unbounded activity. This shifted Life from a visual curiosity to a serious demonstration that fixed local rules can support persistent information-bearing structures. Gardner’s [1971 follow-up](https://www.scientificamerican.com/article/mathematical-games-1971-02/) and an early [universal-computation construction](https://informs-sim.org/wsc74papers/1974_0045.pdf) show how quickly the question moved from patterns to computation.

## 2. Research milestones: from automata to automated discovery

The following are the major milestones **relevant to this project**, rather than a claim to enumerate every work in cellular automata or artificial life. The chronology contains two connected lines: mathematical models of self-organization and computational experiments on life-like behavior.

| Period | Milestone | Contribution to this project’s question |
|---|---|---|
| 1940s–1966 | **John von Neumann’s self-reproducing automata**, developed with Stanisław Ulam’s cellular-space ideas and published posthumously with Arthur Burks’s editing. | Established that reproduction could be investigated as a constructive, rule-based process in an artificial medium. [Primary book](https://books.google.com/books/about/Theory_of_Self_reproducing_Automata.html?id=ktNQAAAAMAAJ). |
| 1952 | **Alan Turing, “The Chemical Basis of Morphogenesis.”** | Showed, in a separate mathematical line, how local reaction and spatial diffusion can turn an initially uniform system into structured patterns. Lenia is not Turing’s chemical model, but both make spatial interaction central to pattern formation. [Original paper](https://www.damtp.cam.ac.uk/user/gold/pdfs/teaching/old_literature/Turing1952.pdf). |
| 1970 | **John Conway’s Game of Life**, introduced publicly by Martin Gardner. | Made autonomous, rule-driven cellular worlds accessible and supplied a compact benchmark for emergence. [Original article](https://www.scientificamerican.com/article/mathematical-games-1970-10/). |
| 1970–1974 | **Gosper’s glider gun and Life computation.** | Demonstrated that a small seed could sustain production of moving patterns and that Life could implement general computation. [Gardner’s follow-up](https://www.scientificamerican.com/article/mathematical-games-1971-02/); [“Life Is Universal!”](https://informs-sim.org/wsc74papers/1974_0045.pdf). |
| 1983 | **Stephen Wolfram’s systematic study of cellular automata.** | Treated simple update rules as models of self-organization and compared the global behaviors that different rules produce. [Original paper](https://journals.aps.org/rmp/abstract/10.1103/RevModPhys.55.601). |
| 1986–1987 | **Christopher Langton’s artificial-life program and the first Artificial Life workshop.** | Reframed the goal from reproducing one biological organism to studying the principles of possible life in synthetic systems. [1986 paper](https://www.sciencedirect.com/science/article/pii/016727898690237X); [Langton’s account of the 1987 workshop](https://www.fisica.unam.mx/personales/mir/langton.pdf). |
| 1991–2004 | **Digital evolution: Tierra and Avida; evolved virtual creatures.** | Tierra and Avida let self-replicating programs mutate and compete; Karl Sims evolved moving bodies and controllers in simulated physics. These are different substrates from Lenia, but establish search and evolution as tools for discovering behavior. [Tierra](https://tomray.me/pubs/alife2/Ray1991AnApproachToTheSynthesisOfLife.pdf); [Sims](https://karlsims.com/papers/siggraph94.pdf); [Avida](https://cse.msu.edu/~ofria/pubs/2004OfriaEtAl.pdf). |
| 2011 | **Stephan Rafler’s SmoothLife.** | Explicitly generalized Life toward continuous states and spatial neighborhoods, showing a path away from the binary grid. [Original preprint](https://arxiv.org/abs/1111.1567). |
| 2019 | **Bert Wang-Chak Chan’s Lenia.** | Introduced a rich family of smooth cellular automata with localized moving and oscillating patterns. It became the substrate used here. [Original paper](https://content.wolfram.com/sites/13/2019/10/28-3-1.pdf). |
| 2022–2024 | **Flow-Lenia and LeniaBreeder.** | Flow-Lenia explored mass conservation and localized parameters; LeniaBreeder used quality-diversity search to discover many self-organizing Lenia patterns. [Flow-Lenia](https://arxiv.org/abs/2212.07906); [LeniaBreeder](https://arxiv.org/abs/2406.04235). |
| 2024 | **Automated Search for Artificial Life (ASAL).** | Used vision-language models to score target phenomena, temporal novelty, and diverse simulations across several substrates. This project adapted its Lenia visual-search methods. [Original paper](https://arxiv.org/abs/2412.17799). |
| 2025–2026 | **Behavioral testing and artificial experimentalists.** | Work on sensorimotor agency and CARL moved evaluation beyond appearance toward robustness, interaction, and experimental control. This project drew screening ideas from that direction; it did not implement CARL. [Agency study](https://pmc.ncbi.nlm.nih.gov/articles/PMC12577699/); [CARL project](https://developmentalsystems.org/carl/). |

The important change across this timeline is methodological. Early work asked what a designed rule *could* do. Later work made enormous rule spaces searchable and asked what kinds of behavior could be *found and measured*. The choice of substrate determines which behaviors are even possible to observe.

## 3. The substrate: why the world matters

A **substrate** is the medium and update mechanism in which a simulation runs: the geometry of space, the state carried at each location, how locations interact, the time step, and the rule parameters. A search algorithm does not create possibilities absent from its substrate. It proposes settings and seeds within the possibilities that the substrate already allows.

Life provides an elegant demonstration of emergence, but its binary cell state and discrete neighbor count make many geometric changes abrupt. A one-cell alteration can destroy a pattern; moving forms occupy a small set of grid-aligned possibilities. At the other extreme, a realistic biological simulator would require many assumptions and much greater computational cost. Lenia offers a useful middle ground: continuous cell values, smooth spatial kernels, and a compact update equation that can be run many times. Its localized forms can be studied through mass, shape, motion, persistence, and response to perturbation. This is why Lenia is suitable for both a zero-player-game demonstration and an automated search. [Chan’s original Lenia paper](https://content.wolfram.com/sites/13/2019/10/28-3-1.pdf) documents the continuous model and its behavior.

This does **not** make Lenia a biological model of a cell. Its colors are visualizations of numerical channels. Its “creatures” are patterns in a dynamical system. The value of the substrate is that it gives a controlled place to test which combinations of local interactions produce coherent, apparently autonomous motion.

### From Life to Lenia

The transition can be understood by changing three ingredients of Life:

| Ingredient | Conway’s Life | Lenia |
|---|---|---|
| Cell state | Dead or alive | Continuous value, usually between 0 and 1 |
| Neighborhood influence | Count nearby live cells | Weighted average through a spatial kernel |
| Update response | Discrete birth/survival decision | Smooth growth function accumulated over a time step |

The conceptual structure remains: a state at time (t), a local interaction, and a fixed rule producing time (t+1). SmoothLife was one historical route toward continuous automata; Lenia developed a particularly fertile family of such rules. [Rafler](https://arxiv.org/abs/1111.1567); [Chan](https://content.wolfram.com/sites/13/2019/10/28-3-1.pdf).

## 4. How Lenia works

Let (A_c(x,t)) be the value of channel (c) at position (x) and time step (t). A **kernel** (K_k) assigns weights to nearby positions. Convolution combines that kernel with an input channel to produce the local **potential** (U_k). A **growth function** converts potential to a positive or negative change. The new state is clipped to the valid range:

\[
U_k(x,t)=(K_k*A_{c_0(k)})(x,t),
\qquad
G_k(U)=h_k\left(2\exp\left[-\frac{(U-m_k)^2}{2s_k^2}\right]-1\right),
\]

\[
A_c(x,t+1)=\operatorname{clip}_{[0,1]}\left(
A_c(x,t)+\frac{1}{T}\sum_{k:c_1(k)=c}G_k(U_k(x,t))
\right).
\]

Here (c_0(k)) and (c_1(k)) are the input and output channels for kernel (k); (m_k) is the potential associated with strongest growth, (s_k) controls the width of that response, (h_k) scales its effect, and (T) controls the time increment. A kernel can be visualized as a ring-shaped field of weights. Every cell senses the surrounding world through the kernel, evaluates the same growth response, and updates. Thus the recurring pipeline is:

```text
current world → weighted neighborhood → potential → growth → next world
```

The project’s three-channel implementation uses **15 kernels** with fixed shapes and channel routing. It runs on a (128\times128) grid with periodic boundaries: a pattern crossing one edge reappears on the opposite edge. FFT-based convolution computes the neighborhood potentials efficiently. The native parameters are radius (R=12) and time scale (T=2). The simulator code preserves the update order of its LeniaBreeder-derived implementation. [Local dynamics](../old/simulation/dynamics.py); [local simulation wrapper](../old/simulation/lenia.py).

Two qualifications matter. First, **the update rule is autonomous**: once a configuration is selected, Lenia needs no optimizer to continue evolving. Second, the color display is a renderer, not part of the rule. The model evolves numerical cell states; an image is produced later so humans and image encoders can inspect them.

## 5. Artificial life: meaning, history, and evidence

The term **artificial life** names a research field concerned with life-like behavior in constructed systems, including programs, robots, and chemical systems. Langton’s 1986 paper argued that cellular automata could provide logical universes for investigating life-like organization; the 1987 workshop helped establish the field. His distinction between *life as we know it* and *life as it could be* motivates synthetic experiments: build a world, observe what self-organizes, and test which properties survive changes to the world. [Langton 1986](https://www.sciencedirect.com/science/article/pii/016727898690237X); [Langton’s later account](https://www.fisica.unam.mx/personales/mir/langton.pdf).

There is no single visual test for life. A moving blob can be an attractive animation, a transient wave, or a persistent organized structure. For this project, the useful operational properties are:

1. **Localization:** activity remains concentrated rather than filling the grid.
2. **Persistence:** the structure continues for a long simulation horizon.
3. **Activity:** it changes over time rather than freezing into an inert image.
4. **Coherence:** it behaves as a connected structure rather than scattered noise.
5. **Robustness:** it survives controlled damage, noise, or small changes to parameters and initialization.
6. **Movement or oscillation:** motion is measured from the trajectory rather than inferred from one frame.

These are tests of **life-like dynamics**, not a universal definition of life. NASA’s non-binding astrobiology working definition emphasizes a *self-sustaining chemical system capable of Darwinian evolution*; Lenia patterns are neither chemical systems nor shown here to reproduce with heritable variation under endogenous selection. External optimization across separate runs is also not the same as evolution occurring *inside* a Lenia world. [NASA’s explanation of its working definition](https://science.nasa.gov/universe/search-for-life/life-on-other-planets-what-is-life-and-what-does-it-need/).

This distinction clarifies the project’s claim. A pattern that stays localized, active, and robust is a strong example of artificial-life-like organization. It does not demonstrate metabolism, biological reproduction, open-ended evolution, consciousness, or a new natural species. The history of the field encourages exploration of such analogies while requiring precise evidence for each one.

## 6. Extensions beyond the basic Lenia world

Lenia is a family of models rather than one fixed rule. A single-channel demonstration helps explain a kernel, a growth curve, a seed, and one update step. More channels and kernels allow interactions that the simple demonstration cannot express. This project’s research substrate adopted a **three-channel, 15-kernel `5N7KKM` LeniaBreeder configuration**, distinct from the simpler interactive teaching view in [`live/`](../live/). It searches offsets to kernel growth parameters and the initial three-channel seed, while keeping the kernel shapes, channel connections, grid size, and time scale fixed. [LeniaBreeder paper](https://arxiv.org/abs/2406.04235); [local implementation](../old/simulation/lenia.py).

Other published extensions point to different research questions:

- **Flow-Lenia** adds mass conservation and localized parameters, addressing limitations of ordinary Lenia when studying interacting, evolving forms in one world. It is related work, **not this project’s substrate**. [Flow-Lenia paper](https://arxiv.org/abs/2212.07906).
- **LeniaBreeder** uses quality-diversity methods to discover many autonomous patterns instead of tuning one by hand. Its rule family supplies the starting point for this project’s simulator. [LeniaBreeder paper](https://arxiv.org/abs/2406.04235).
- **ASAL** uses foundation-model embeddings to search for target phenomena, temporally novel trajectories, and diverse simulations. This project adapts its target and illumination ideas in Lenia. [ASAL paper](https://arxiv.org/abs/2412.17799).
- **ASAL++** explores evolving the *targets* themselves with a second model; **CARL** explores agents that intervene in Lenia to discover and control self-organizing patterns. These are later research directions, **not implemented here**. [ASAL++](https://arxiv.org/abs/2509.22447); [CARL](https://developmentalsystems.org/carl/).

The common thread is that richer substrates create more behavior, but also larger spaces to search. The extension needed for this mini-project was therefore a **search machine** around Lenia.

## 7. Our search machine

### 7.1 What is searched?

A proposed configuration is a vector of **3,117 values**:

\[
45\text{ offsets for }(m,s,h)\text{ across 15 kernels}
\quad + \quad 32\times32\times3=3{,}072\text{ initial cell values}.
\]

The offsets are transformed into valid model parameters, and the seed patch is placed in the center of the three-channel world. Each candidate is then simulated. The search is broad within this **one fixed Lenia family**, but it does not invent arbitrary new update laws. [Local wrapper](../old/simulation/lenia.py); [project report](../old/docs/MINI_PROJECT_REPORT.md).

### 7.2 Route A: target-guided search

The first route asks for a desired appearance. A text prompt is encoded by MobileCLIP2-S2; Sep-CMA-ES proposes candidate vectors; Lenia generates a trajectory; eight sampled frames are encoded and compared with the text vector by cosine similarity. Better-scoring proposals inform the next optimizer generation. The saved run used **“a biological cell under the microscope”**, a population of 16, 1,000 generations, and 256 simulation steps per evaluation. Its best recorded similarity was **0.3447**. This is an image–text score, **not** a probability that the output is biologically alive. [Search code](../old/search/target.py); [experiment audit](../old/docs/AUDIT.md).

### 7.3 Route B: visual illumination

A target phrase can narrow the search toward what a model already recognizes. The second route instead maintains an archive of visually diverse outcomes. It samples archived parents, mutates them, simulates the children, encodes rendered outcomes, and removes redundant entries according to nearby embedding similarity. The recorded run performed **10,000 iterations with 32 children each**: **320,000 proposed mutations** yielded a retained archive of **5,000 unique configurations**. Final mean nearest-neighbor novelty was **0.1076**, defined as one minus cosine similarity. This is diversity in an image-feature space; two visually different patterns can still have the same fate, and visually similar patterns can behave differently. [Illumination code](../old/search/illumination.py); [project report](../old/docs/MINI_PROJECT_REPORT.md).

### 7.4 Numerical screen and behavior search

To distinguish attractive images from sustained dynamics, every archive configuration was run for **5,000 native-grid steps**. The screen measured mass, occupied area, temporal variation, connected-component coherence, activity, and periodic-aware movement. Of 5,000 archive entries, **957** passed the initial boundedness filter, **606** met calibrated persistence and coherence checks, and **86** also met the movement rule. These are nested screening counts, not 86 verified organisms. The thresholds are operational choices for this implementation, not universal laws of life. [Metric code](../old/evaluation/solitons.py); [project report](../old/docs/MINI_PROJECT_REPORT.md).

Promising candidates then seeded neighborhood mutation, MAP-Elites behavior-space exploration, and separable CMA-ES refinement. The saved campaigns contain **500,000 neighborhood evaluations** and **1,000,000 quality-diversity evaluations**, with a random baseline using equal simulation-step budgets for the main comparisons. Evaluation counts are search effort, not counts of distinct persistent patterns. [Behavior search](../old/search/behavior.py); [refinement](../old/search/refine.py).

### 7.5 Stronger verification

A separate verification stage tested **180 candidates** using 10,000-step unperturbed controls and four perturbation families: damage, noise, parameter changes, and initialization changes. Seven candidates passed the specified localization, activity, and robustness conditions, including at least **75% survival in each perturbation family**. The seven were classified as **two moving** and **five oscillating** patterns. The two movers measured **0.812** and **0.370 native-grid pixels per update** under the project’s periodic-aware estimator. Twenty selected ranked candidates also passed 20,000-step unperturbed controls; that result applies only to those selected twenty. [Verification code](../old/experiments/verify_solitons.py); [metrics](../old/evaluation/solitons.py); [project report](../old/docs/MINI_PROJECT_REPORT.md).

The seven verified configurations are bundled as complete parameter vectors in [`old/simulation/presets.json`](../old/simulation/presets.json), so they can be replayed without the separate experiment archive. The original run archive referenced by the mini-project report is not present in this checkout; the counts above come from the recorded report and audit rather than a fresh execution of those GPU campaigns. [Archived project README](../old/README.md).

## 8. Conclusion

Zero-player games show how a world can act after its designer stops making moves. Life made that idea concrete with binary cells; continuous automata made the geometry and dynamics smoother; Lenia supplied a fertile, computationally tractable substrate for persistent local forms. Artificial-life research supplied the larger question: which properties of living systems can self-organize in an artificial medium, and how should those properties be tested?

This project answers a narrower, measurable version. It built a repeatable pipeline that proposes Lenia configurations, simulates them, searches by text resemblance and visual diversity, then screens and perturbs the trajectories. The saved record supports a 5,000-member visual archive and seven robust localized patterns under stated tests. It supports **automated discovery of life-like computational behavior** in one Lenia family. It leaves open the harder questions of reproduction, endogenous evolution, ecology, and whether richer artificial worlds could sustain those processes without an external search loop.
