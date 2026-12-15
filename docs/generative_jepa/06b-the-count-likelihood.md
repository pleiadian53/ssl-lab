# Part 6b — The count likelihood

*A close-up of the negative binomial from [chapter 6](06-route-a-latent-decoder-head.md): what each factor of the formula does, where the formula comes from, and how to compute it without numbers that overflow.*

The decoder of chapter 6 is trained to make the observed counts **likely**: among all the distributions it could return, it should return one under which the real cell is as probable as possible. The losses we know from other data do the same thing. Minimizing a squared error maximizes a Gaussian likelihood, and minimizing a binary cross-entropy maximizes a Bernoulli likelihood. For counts we need the probability of a count, and this page builds it up.

## One gene

Start with a single gene. The negative-binomial probability of observing a count $x$, given mean $\mu$ and dispersion $\kappa$, is

$$
p(x \mid \mu, \kappa) = \frac{\Gamma(x + \kappa)}{x! \cdot \Gamma(\kappa)} \left(\frac{\kappa}{\kappa + \mu}\right)^{\kappa} \left(\frac{\mu}{\kappa + \mu}\right)^{x}.
$$

Here is what each factor does:

- $\Gamma$ is the **gamma function**, the factorial generalized to real numbers ($\Gamma(n) = (n-1)!$ for integer $n$). The leading fraction is the *combinatorial normalizer*, doing the job the binomial coefficient does for integer counts. We need $\Gamma$ rather than plain factorials precisely because $\kappa$ is a *real-valued* dispersion knob the network learns, not an integer.
- Write $q = \kappa/(\kappa + \mu)$. The last two factors are then $q^{\kappa}(1-q)^{x}$, the familiar "successes and failures" shape of a negative binomial. It is worth recalling *why* that shape carries the name, in our own symbols: the negative binomial classically counts how many **failures** you see before a target number of **successes**, when each independent trial succeeds with probability $q$. In that reading $\kappa$ is the number of successes you are waiting for, $x$ (the gene count) is the number of failures that occur first, $q^{\kappa}$ is the probability of those $\kappa$ successes, $(1-q)^{x}$ the probability of those $x$ failures, and the leading $\Gamma$-fraction counts the ways to interleave them: it is exactly the generalized binomial coefficient $\binom{x + \kappa - 1}{x}$. In our use $\kappa$ is a learned real number and not a number of successes, which is why the factorials become $\Gamma$'s. The story still helps in reading $q^{\kappa}(1-q)^{x}$. This distribution has mean $\mu$ and **variance $\mu + \mu^2/\kappa$**: a small $\kappa$ means a large variance (heavily overdispersed), and $\kappa \to \infty$ collapses the variance back to $\mu$, recovering the Poisson. So $\kappa$ says how far the counts may vary beyond plain counting noise.

## Where the formula comes from

The negative binomial follows from a two-stage story about how a count is produced. First, the cell's true expression level for the gene, a rate $\lambda$, varies from cell to cell even among identical cells. Model that variation as a Gamma distribution with shape $\kappa$ and rate $\beta = \kappa / \mu$,

$$
p(\lambda) = \frac{\beta^{\kappa}}{\Gamma(\kappa)} \lambda^{\kappa - 1} e^{-\beta \lambda},
$$

whose mean is $\kappa / \beta = \mu$ and whose variance is $\kappa / \beta^2 = \mu^2 / \kappa$. Second, sequencing captures molecules at that rate, so given $\lambda$ the observed count is Poisson, $p(x \mid \lambda) = e^{-\lambda} \lambda^{x} / x!$. The cell's rate is never observed, so the probability of a count averages over it:

$$
p(x) = \int_0^\infty \frac{e^{-\lambda} \lambda^{x}}{x!} \cdot \frac{\beta^{\kappa}}{\Gamma(\kappa)} \lambda^{\kappa - 1} e^{-\beta \lambda} \mathrm{d}\lambda = \frac{\beta^{\kappa}}{x! \cdot \Gamma(\kappa)} \int_0^\infty \lambda^{x + \kappa - 1} e^{-(1 + \beta) \lambda} \mathrm{d}\lambda .
$$

The remaining integral is a standard Gamma integral, $\int_0^\infty \lambda^{a - 1} e^{-b \lambda} \mathrm{d}\lambda = \Gamma(a) / b^{a}$, here with $a = x + \kappa$ and $b = 1 + \beta$. Substituting it, and using $\beta / (1 + \beta) = \kappa / (\kappa + \mu)$ and $1 / (1 + \beta) = \mu / (\kappa + \mu)$, gives exactly the formula above. The variance splits along the same two stages: the Poisson sampling contributes $\mu$, the cell-to-cell spread of the rate contributes $\mu^2 / \kappa$, and together they give $\mu + \mu^2 / \kappa$. So $\kappa$ measures how much the underlying rate varies between cells, and a large $\kappa$ means it barely varies and the counts are nearly Poisson. The same two stages are how a decoder *samples* a count: draw a rate from the Gamma, then a count from the Poisson.

## Computing it

Implementations never evaluate $\Gamma$ itself, because its values are astronomically large. In 32-bit floating point, $\Gamma(z)$ exceeds the largest representable number once $z$ passes about $35$, and gene counts routinely reach the hundreds. The ratio $\Gamma(x + \kappa) / (x! \cdot \Gamma(\kappa))$ is moderate, but its numerator and denominator are not. Taking logarithms turns the products and ratios into sums of terms that each stay small, which is one reason the loss is written as a log-likelihood in the first place, and the log-gamma function $\log \Gamma$ (`torch.lgamma` in PyTorch) computes each logarithm directly, without ever forming $\Gamma$. It accepts real arguments and is differentiable, with the digamma function as its derivative, which matters because $\kappa$ is a learned real number rather than an integer. The factorial is handled the same way, since $\log(x!) = \log \Gamma(x + 1)$.

## A whole cell, and the training loss

A whole cell is a product over its genes (counts taken conditionally independent given the latent). Taking the **log** turns that product into a numerically stable sum, so the cell's log-likelihood is

$$
\log p(x \mid \mu, \kappa) = \sum_{g} \Big[ \log\Gamma(x_g + \kappa_g) - \log\Gamma(\kappa_g) - \log(x_g!) + \kappa_g \log\frac{\kappa_g}{\kappa_g + \mu_g} + x_g \log\frac{\mu_g}{\kappa_g + \mu_g} \Big],
$$

over genes $g$, with $\mu_g = \ell \cdot \rho_g$. The training loss is the **negative** log-likelihood, averaged over the $N$ cells in a batch:

$$
\mathcal{L}_{\mathrm{NB}} = -\frac{1}{N} \sum_{i=1}^{N} \log p\big(x^{(i)} \mid \mu^{(i)}, \kappa^{(i)}\big).
$$

Minimizing $\mathcal{L}_{\mathrm{NB}}$ *is* maximizing the likelihood; gradients flow back through $\mu = \ell\rho$ and $\kappa$ into the decoder. (As a small practical note, the $\log(x_g!)$ term does not depend on any parameter, so it is a constant you can drop during optimization.)

## Extra zeros

Some datasets hold even more zeros than a negative binomial expects. The **zero-inflated** negative binomial (ZINB) adds one mixture step. With a per-gene dropout probability $\pi_g$, each gene's count is a *mixture*: a structural zero with probability $\pi_g$, otherwise an NB draw:

$$
p_{\mathrm{ZINB}}(x_g) = \pi_g \cdot \mathbf{1}[x_g = 0] + (1 - \pi_g)\cdot \mathrm{NB}(x_g \mid \mu_g, \kappa_g).
$$

Here $\mathbf{1}[x_g = 0]$ is one when the count is zero and zero otherwise. A **zero** can arise in two ways: the gene dropped out, with probability $\pi_g$, or the negative binomial itself produced a zero. A **positive** count can only come from the NB term, scaled by $(1 - \pi_g)$. The loss is again the negative log of this, summed over genes and averaged over cells. For the data in this project the plain negative binomial is enough.

The recipe works for any kind of data: write down the distribution the measurements follow, and train on its negative log-likelihood. This loss is the term $\mathcal{L}_{\mathrm{decode}}$ that appears in the following chapters.

---

*Back to [Part 6, a decoder on the latent](06-route-a-latent-decoder-head.md). Before this: [6a, from rate to counts](06a-rate-library-size-and-counts.md). Next chapter: [Part 7](07-route-b-variational-and-beyond-gaussian.md).*
