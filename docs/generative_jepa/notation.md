# Notation Reference — Generative JEPA

Every symbol used in the **Generative JEPA** series, with a way to read it aloud, its meaning in plain words, and the chapter where it first appears. It can stay open in a second tab while reading. The tables follow the three parts of the [series overview](index.md): Part I makes something new, Part II makes what was asked for, and Part III chooses what to do. The column "First" gives the chapter number, and a number with a letter, such as 6b, is a companion page. A few symbols appear only on companion pages, and they are listed in the last tables.

The series uses the convention of I-JEPA: the encoder is $f_\theta$ and the predictor is $g_\phi$. The [Operator World Models](../operator_world_models/index.md) series writes the encoder as $E$ and uses the letter $f$ for its operator. The two encoders are the same object, named to keep each series consistent on its own, and [chapter 10](10-route-d-world-model-planning.md) translates between the two in its section *Notation across the two series*.

## Letters with more than one meaning

A few letters do different jobs in different chapters. The context always says which one is meant.

- $\pi$ is the **prior** $\pi(z \mid z_b, z_p)$ of [chapter 7](07-route-b-variational-and-beyond-gaussian.md), the **dropout probability** $\pi_g$ of the zero-inflated count model in [companion 6b](06b-the-count-likelihood.md), and the **policy** $\pi_\psi$ of the Operator World Models series, which chapter 10 mentions.
- $t$ is the **flow time** $t \in [0, 1]$ of chapters [2](02-the-latent-prior.md) and [9](09-conditional-flow-prior.md), the **diffusion step** $t \in \{0, \dots, T\}$ of [chapter 8](08-route-c-conditioned-diffusion.md), and the **time step** of a sequence of actions in chapters [10](10-route-d-world-model-planning.md) and [12](12-application-digital-phenotyping.md). Accordingly, $z_t$ is a point on a flow path in chapter 2 and the state at time $t$ in chapter 10.
- $\mu$ and $\sigma$ are the per-coordinate **mean and standard deviation** used to standardize the map in chapter 2, $\mu$ alone is the **mean count** of the negative binomial in [chapter 6](06-route-a-latent-decoder-head.md), and $\mu_\pi, \sigma_\pi$ are the **center and spread of the prior** in chapter 7.
- $p$ is a **probability distribution** in $p(z)$ or $p(x \mid z)$, and the **intervention** itself in $z_p = e(p)$ from chapter 7 on.
- $e$ is the **embedding** of an intervention, $e(p)$, in chapter 7, while $e_p$ is the **size-aware error** of [chapter 11](11-application-computational-biology.md).
- $\varepsilon$ is the noise that is stretched and shifted into a sample in chapter 7, and $\epsilon$ is the noise added to data in diffusion, chapter 8.
- $\beta$ is the **noise schedule** $\beta_t$ of chapter 8 and the **rate** of the Gamma distribution in companion 6b.
- $q$ is the **posterior** $q_\phi$ of chapter 7 and the **success probability** $q = \kappa / (\kappa + \mu)$ in companion 6b.
- $\lambda$ is the **rate** of a gene in a cell in companion 6b, and with a subscript, $\lambda_{\mathrm{kl}}$ or $\lambda_{\mathrm{dec}}$, a **loss weight** in chapter 7.
- $s$ is the **setup** $s = (z_b, z_p)$ in [companion 7b](07b-the-prior-and-the-kl-term.md) and the **guidance scale** in [companion 9b](09b-classifier-free-guidance.md).
- $D$ is the **decoder** $D_\omega$ of [chapter 3](03-the-decoder.md) and, on companion pages, the **number of coordinates** of the map.
- $f$ is the **encoder** $f_\theta$ in this series and the **operator** in the Operator World Models series.

## Part I: make something new

### What it means to generate, and the encoder (chapters 0 and 1)

| Symbol | Read as | Meaning | First |
|---|---|---|---|
| $x$ | "x" | One example: an image, a cell, a stretch of recording | 0 |
| $p_{\mathrm{data}}(x)$ | "p-data of x" | The distribution real examples are drawn from: high where realistic examples live and near zero elsewhere. Nobody sees it, only draws from it | 0 |
| $p_\vartheta(x)$, $\vartheta$ | "p-vartheta of x" | The distribution a generative model defines, and the parameters it is defined by | 0 |
| $\sim$ | "is drawn from" | $z \sim p(z)$ says that $z$ is a random draw from $p(z)$ | 0 |
| $z$ | "z" | A point on the map: the **latent** or **embedding** of an example. In Part I it has 128 coordinates, in chapter 11 it has 256, and in chapter 12 the state has twelve | 0 |
| $p(z)$ | "p of z" | The **prior**: which points on the map are believable, so that a new one can be drawn | 0 |
| $p(x \mid z)$ | "p of x given z" | The **decoder** written as a distribution: what data a point on the map turns into | 0 |
| $f_\theta$, $\theta$ | "f-theta" | The **encoder** and its weights. It turns the visible patches of an example into embeddings, one per patch | 1 |
| $g_\phi$, $\phi$ | "g-phi" | The **predictor** and its weights. In chapter 1 it receives the embeddings of the context and the positions of the hidden patches, and predicts the embeddings of the hidden patches. Later it receives a baseline and an intervention, chapters 5 to 7, or a state and an action, chapter 10 | 1 |
| $f_{\bar\theta}$, $\bar\theta$ | "f-theta-bar" | The **target encoder**: a slow copy of the encoder that says what the hidden embeddings should have been. It is never trained directly | 1 |
| $\bar\theta \leftarrow m \bar\theta + (1-m)\theta$ | | The update of the target encoder, a running average of the encoder's weights | 1 |
| $m$ | "m" | The **momentum** of that running average. It rises from $0.996$ to $1$ during training | 1 |
| $x_{\mathrm{ctx}}$ | "x-context" | The **context**: the visible patches the encoder sees | 1 |
| $\mathrm{tgt}$ | "target" | The positions of the **target** patches, the hidden ones whose embeddings are predicted | 1 |
| $\mathcal{L}(\theta, \phi)$ | "L" | The JEPA loss: the distance between predicted and target embeddings | 1 |
| $\mathrm{SmoothL1}$ | "smooth L-one" | A distance that behaves like a squared error for small differences and like an absolute error for large ones | 1 |
| $\mathbb{E}$ | "expectation" | The average over whatever the subscript names, for example over images and random choices of what to hide | 1 |
| $\mathrm{sg}$ | "stop-grad" | **Stop-gradient**: its argument is treated as a fixed target and is not adjusted by training | 1 |
| $\mathrm{pool}$ | "pool" | The average of the patch embeddings, which gives one point per image | 1 |

### The latent prior (chapter 2)

| Symbol | Read as | Meaning | First |
|---|---|---|---|
| $z_0$ | "z-zero" | A point of **noise**, where a journey from noise to data starts | 2 |
| $z_1$ | "z-one" | A **data point** on the map, where the journey ends | 2 |
| $t$ | "t" | The **flow time**, from $0$ at the noise to $1$ at the data | 2 |
| $z_t$ | "z at t" | The point on the straight line between noise and data at time $t$, $z_t = (1-t) z_0 + t z_1$ | 2 |
| $u_t$ | "u at t" | The velocity along that line, $u_t = z_1 - z_0$, which is the training target | 2 |
| $v_\eta(z, t)$, $\eta$ | "v-eta" | The learned **velocity field** and its weights: which way and how fast a point at place $z$ and time $t$ should move | 2 |
| $\mathcal{L}_{\mathrm{CFM}}$ | "L-CFM" | The **conditional flow-matching** loss: the squared difference between the field and the velocity of the line | 2 |
| $\mathcal{N}(0, I)$, $I$ | "normal zero, I" | The standard Gaussian, with mean zero and unit spread in every direction; $I$ is the identity matrix | 2 |
| $z^{*}$ | "z-star" | A **sampled point**: where noise ends up after following the field to $t = 1$ | 2 |
| $\hat z^{*}$ | "z-star-hat" | The same sampled point in standardized coordinates, before the standardization is undone | 2 |
| $\mu$, $\sigma$ | "mu, sigma" | The mean and standard deviation of each coordinate of the map, used to standardize the map before training the flow | 2 |
| $\Delta t$ | "delta t" | The size of one small step when the field is followed in code | 2 |
| $\lVert \cdot \rVert$ | "norm" | The length of a vector; $\lVert \cdot \rVert^2$ is its squared length | 2 |

### The decoder and sampling (chapters 3 and 4)

| Symbol | Read as | Meaning | First |
|---|---|---|---|
| $D_\omega$, $\omega$ | "D-omega" | The **decoder** and its weights: it turns a point on the map into data | 3 |
| $\mathcal{L}_{\mathrm{rec}}$ | "L-rec" | The **reconstruction loss** of the digit decoder | 3 |
| $\mathrm{BCE}$ | "B-C-E" | **Binary cross-entropy**, the loss that reads each pixel as a probability of ink | 3 |
| $\tilde x$ | "x-tilde" | A **generated example**, for instance $\tilde x = D_\omega(z^{*})$ | 4 |

## Part II: make what was asked for

### Conditions and outcomes (chapters 5 and 7)

| Symbol | Read as | Meaning | First |
|---|---|---|---|
| $c$ | "c" | The **condition**: what was done or asked for, such as a gene, a drug, a meal or a digit class. From chapter 8 on it is often the pair $c = (z_b, z_p)$ | 5 |
| $z_{\mathrm{ctx}}$ | "z-context" | The embedding of the starting situation in chapters 5 and 6; from chapter 7 on it is called $z_b$ | 5 |
| $\hat z$ | "z-hat" | A **predicted or sampled point** on the map for an outcome | 5 |
| G1, G2 | "gap one, gap two" | The two gaps between JEPA and an answer: G1 is a distribution over outcomes, G2 a decoder to data | 5 |
| $x_b$, $z_b$ | "z-b" | The **baseline**: the situation we start from, such as an untouched cell, and its embedding $z_b = f_\theta(x_b)$ | 7 |
| $p$ | "p" | The **intervention** itself: a gene switched on, a drug, a logged action | 7 |
| $e$ | "e" | A small learned table or network that turns an intervention into a vector | 7 |
| $z_p$ | "z-p" | The **intervention vector**, $z_p = e(p)$. It comes from $e$, not from the encoder | 7 |
| $x_{\mathrm{out}}$ | "x-out" | The **outcome**: the measured cell after the intervention, available only during training | 7 |
| $z'$ | "z-prime" | On companion pages 7a, 7b and 7c, the embedding of the real outcome by the target encoder, $z' = f_{\bar\theta}(x_{\mathrm{out}})$, the target a prediction is matched against. In chapter 11, the state after an affine map, $z' = (I + M) z + b$ | 7a |

### The count decoder (chapter 6 and companion 6b)

| Symbol | Read as | Meaning | First |
|---|---|---|---|
| $\mathrm{softmax}$ | "softmax" | Turns a list of numbers into positive shares that add up to one | 6 |
| $\rho$, $\rho_g$ | "rho" | The **shares** of the genes in a cell's transcripts, $\rho = \mathrm{softmax}(\text{decoder}(z))$, adding up to one | 6 |
| $\ell$ | "ell" | The **library size**: how many molecules were counted in the cell, over the genes the model covers. It is given, not predicted | 6 |
| $\mu$, $\mu_g$ | "mu" | The **mean count** of the negative binomial, $\mu = \ell \cdot \rho$, or $\mu_g = \ell \cdot \rho_g$ for gene $g$ | 6 |
| $\kappa$, $\kappa_g$ | "kappa" | The **dispersion**: how strongly cells vary around the mean. The variance is $\mu + \mu^2 / \kappa$, and a large $\kappa$ gives back the Poisson | 6 |
| $\mathrm{NB}(\mu, \kappa)$ | "negative binomial" | The **negative binomial**, a distribution over whole numbers with mean $\mu$ and dispersion $\kappa$ | 6 |
| $g$, $x_g$ | "x-g" | The index of a gene, and the observed **count** of gene $g$ in a cell | 6b |
| $\Gamma$, $\log \Gamma$ | "gamma, log-gamma" | The **gamma function**, the factorial extended to real numbers with $\Gamma(n) = (n-1)!$, and its logarithm, which is what code computes | 6b |
| $q$ | "q" | In 6b, the success probability $q = \kappa / (\kappa + \mu)$ of the negative binomial's story of successes and failures | 6b |
| $\lambda$ | "lambda" | In 6b, a cell's true **rate** for a gene, which varies from cell to cell following a Gamma distribution | 6b |
| $\beta$ | "beta" | In 6b, the **rate** of that Gamma distribution, $\beta = \kappa / \mu$ | 6b |
| $N$, $x^{(i)}$ | "N, x-i" | The number of cells in a batch, and the counts of cell $i$ | 6b |
| $\mathcal{L}_{\mathrm{NB}}$ | "L-NB" | The **negative log-likelihood** of the counts under the negative binomial, averaged over a batch | 6b |
| $\mathcal{L}_{\mathrm{decode}}$ | "L-decode" | The decoding term in general: how unlikely the real data are under the decoder. For counts it is $\mathcal{L}_{\mathrm{NB}}$ | 6b |
| $\mathrm{ZINB}$, $\pi_g$ | "zinb, pi-g" | The **zero-inflated** negative binomial, and its probability $\pi_g$ that gene $g$ shows a zero because it dropped out | 6b |
| $\mathbf{1}[\cdot]$ | "indicator" | One when the statement in brackets is true, zero otherwise | 6b |

### A predictor that knows its uncertainty (chapter 7)

| Symbol | Read as | Meaning | First |
|---|---|---|---|
| $\pi(z \mid z_b, z_p)$ | "pi" | The **prior**: the distribution over the outcome that the predictor returns, before the outcome is seen. It is what generation samples | 7 |
| $\mu_\pi$, $\sigma_\pi$ | "mu-pi, sigma-pi" | The **center and spread** of the prior for each coordinate, $(\mu_\pi, \sigma_\pi) = g_\phi(z_b, z_p)$ | 7 |
| $\mathrm{diag}(\cdot)$ | "diag" | A matrix with the given numbers on its diagonal and zeros elsewhere | 7 |
| $\varepsilon$, $\odot$ | "epsilon, times" | Standard noise, $\varepsilon \sim \mathcal{N}(0, I)$, and the product coordinate by coordinate, as in $\hat z = \mu_\pi + \sigma_\pi \odot \varepsilon$ | 7 |
| $q_\phi(z \mid z_b, z_p, x_{\mathrm{out}})$ | "q-phi" | The **posterior**: the distribution returned by a second network that also reads the real outcome. It is used only during training | 7 |
| $\mathrm{KL}(q_\phi \Vert \pi)$ | "K-L" | The **Kullback–Leibler divergence** between posterior and prior: zero when they agree, growing as they part. It ties the two together | 7 |
| $\mathcal{L}_{\mathrm{predict}}$ | "L-predict" | JEPA's own term inside Route B: the predicted center must be close to the embedding of the real outcome | 7 |
| $\mathcal{L}$ | "L" | The complete loss of Route B, $\mathcal{L}_{\mathrm{predict}} + \lambda_{\mathrm{kl}} \mathrm{KL}(q_\phi \Vert \pi) + \lambda_{\mathrm{dec}} \mathcal{L}_{\mathrm{decode}}$ | 7 |
| $\lambda_{\mathrm{kl}}$, $\lambda_{\mathrm{dec}}$ | "lambda-KL, lambda-dec" | The **weights** of the KL term and the decoding term. Too much weight on the KL term and the posterior stops telling outcomes apart; too little and prior and posterior drift apart | 7 |
| $\mu_q$, $\sigma_q$ | "mu-q, sigma-q" | The **center and spread of the posterior** for each coordinate, returned by the network that reads the outcome | 7a |
| $\mathcal{L}_{\mathrm{KL}}$ | "L-KL" | The KL term written as a loss, $\mathrm{KL}(q_\phi \Vert \pi)$ | 7b |
| $s$ | "s" | In 7b, the **setup** $s = (z_b, z_p)$, the baseline together with the intervention, used to keep the derivation of the lower bound short | 7b |
| $p_\omega(x \mid z)$ | "p-omega of x given z" | The distribution over data that the decoder, with weights $\omega$, returns for a latent $z$ | 7b |

### Conditioned diffusion (chapter 8)

| Symbol | Read as | Meaning | First |
|---|---|---|---|
| $x_0$, $x_t$, $x_T$ | "x-zero, x-t, x-T" | The clean example, the example after $t$ steps of adding noise, and pure noise after the last step | 8 |
| $T$, $t$ | "T, t" | The number of noising steps, and the index of one step | 8 |
| $\beta_t$ | "beta-t" | How much noise step $t$ adds | 8 |
| $\bar\alpha_t$ | "alpha-bar-t" | The share of the original signal's power that survives to step $t$, $\bar\alpha_t = \prod_{s=1}^{t} (1 - \beta_s)$ | 8 |
| $\epsilon$ | "epsilon" | The noise added to the clean example | 8 |
| $\epsilon_\theta$ | "epsilon-theta" | The network that names the added noise; $\epsilon_\theta(x_t, t, c)$ is the version steered by the condition. Its weights are written $\theta$ in chapter 8, unrelated to the encoder's | 8 |
| $\mathcal{L}_{\mathrm{diff}}$ | "L-diff" | The **diffusion loss**: the squared difference between the added noise and the network's guess | 8 |
| score, $\nabla_z \log p$ | "score" | The gradient of the log-probability: the direction toward more probable points. Chapter 8 introduces it in words, and companion 9b writes it out | 8 |

### The conditional flow prior (chapter 9)

| Symbol | Read as | Meaning | First |
|---|---|---|---|
| $v_\eta(z, t, c)$ | "v-eta" | The **conditioned velocity field**: chapter 2's field with the condition as one more input | 9 |
| $p(z \mid c)$ | "p of z given c" | The distribution of points that fit the condition, which the conditional flow samples | 9 |

## Part III: choose what to do

### Planning, operators and scores (chapters 10 to 12)

| Symbol | Read as | Meaning | First |
|---|---|---|---|
| $t$ | "t" | A **time step** in a sequence, five minutes in the glucose models | 10 |
| $x_t$, $z_t$ | "z-t" | What was observed up to time $t$, and the state, $z_t = f_\theta(x_t)$ | 10 |
| $a_t$ | "a-t" | The **action** taken between $t$ and $t + 1$: grams eaten, units of insulin, a walk | 10 |
| $\hat z_{t+1}$, $\hat z_{t+k}$ | "z-hat" | Predicted states, one step ahead and $k$ steps ahead, from rolling the predictor forward | 10 |
| $H$ | "H" | The **horizon**: how many steps a plan looks ahead | 10 |
| $\mathcal{E}$ | "energy" | The **planning energy**: a cost that is low for good plans | 10 |
| $x_{\mathrm{goal}}$, $z_{\mathrm{goal}}$ | "z-goal" | A goal stated as an example, and its point on the map, $z_{\mathrm{goal}} = f_\theta(x_{\mathrm{goal}})$ | 10 |
| $r$ | "r" | A **readout**: a small map that turns a state into a measurable quantity such as glucose | 10 |
| $\hat y_{t+k}$ | "y-hat" | The predicted quantity, $\hat y_{t+k} = r(\hat z_{t+k})$; in chapter 10, glucose above its resting level | 10 |
| $a_t^{*}$, $\arg\min$ | "a-star, arg-min" | The actions of the best plan, the ones with the lowest energy | 10 |
| $M(a_t)$ | "M of a-t" | A square matrix built from the action, with one row and column per coordinate of the state. Each kind of action has a learned matrix, its **generator**, and $M(a_t)$ adds them up, each weighed by the amount of its action | 10 |
| $\exp$ | "exp" | The **matrix exponential**. $\exp(M)$ can always be undone, and the eigenvalues of $M$ say whether an action pushes the state away from rest or lets it settle | 10 |
| $b(a_t)$ | "b of a-t" | A vector built from the action, the **shift** of the operator $\hat z_{t+1} = \exp\big(M(a_t)\big) \hat z_t + b(a_t)$ | 10 |
| CEM | "C-E-M" | The **cross-entropy method**: draw plans, keep the best few, called the **elites**, fit a narrower distribution to them, repeat | 10 |
| $\Delta r$ | "delta r" | The correlation between the predicted and the measured average change of the 20 genes a perturbation moves most. $1$ is perfect | 11 |
| $e_p$ | "e-p" | The **size-aware error**: the distance between predicted and measured change, divided by the size of the measured change. $0$ is perfect, and predicting no change scores $1$ | 11 |
| $I$, $M$, $b$ | | In chapter 11's plain affine map $z' = (I + M) z + b$: the identity matrix, a matrix and a vector | 11 |

### Letters of the Operator World Models series (chapter 10)

Chapter 10 has a table that translates these into this series' notation. They appear here only in that table and on companion page 7c.

| Symbol | Meaning there | Here |
|---|---|---|
| $E$, $E_\xi$, $E_{\bar\xi}$ | The encoder, its online version and its slow copy | $f_\theta$ and $f_{\bar\theta}$ |
| $f_{\theta(c)}(z) = \exp(M_{\theta(c)}) z + b$ | The operator chosen by the action | $g_\phi(z, a)$, in the form $\exp\big(M(a)\big) z + b(a)$ |
| $c_t$, $\theta(c_t)$ | The action, and the operator parameters it selects | $a_t$ |
| $\pi_\psi(z, c_t)$ | A learned policy that chooses the action | A search such as the cross-entropy method |

## Symbols of the close-ups

| Symbol | Read as | Meaning | First |
|---|---|---|---|
| $D$ | "D" | The number of coordinates of the map | 7b, 9a |
| $\phi^c_t$ | "phi-c-t" | The **flow map**: where a point that started at $z_0$ is at time $t$ under condition $c$ | 9a |
| $\Phi_c$ | "capital phi-c" | The flow map at time one, which sends a point of noise to a generated point | 9a |
| $(\Phi_c)_* \mathcal{N}(0, I)$ | "push-forward" | The distribution of $\Phi_c(z_0)$ when $z_0$ is drawn from $\mathcal{N}(0, I)$ | 9a |
| $p_\eta(z \mid c)$ | "p-eta of z given c" | The distribution the conditional flow samples, defined as that push-forward | 9a |
| $T_\phi$ | "T-phi" | The map that turns noise into a sample of the predictor's distribution; for a Gaussian, $\varepsilon \mapsto \mu_\pi + \sigma_\pi \odot \varepsilon$ | 9a |
| $s$ | "s" | The **guidance scale** of classifier-free guidance: $1$ samples the conditional flow as trained, and larger values lean harder into the condition | 9b |
| $\varnothing$ | "null" | The empty condition: no condition given | 9b |
| $p_{\mathrm{drop}}$ | "p-drop" | How often the condition is hidden during training, so that one network learns both the conditional and the unconditional field | 9b |

---

*Series home: [Generative JEPA](index.md).*
