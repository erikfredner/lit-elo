# How large language models rank the US literary canon

## Introduction

Empirical studies of literacy canons face a fundamental problem: literary canons consist of a finite number of authors and works, but it is not possible to comprehensively enumerate them. As John Guillory has argued, it is not possible for that list to ever be comprehensively enumerated in any particular time or place because canons are always already contested, and any particular finite canon (say, a new edition of a Norton Anthology) must be studied in relation to both what it includes and what it excludes.

Less often discussed but no less important is that canonicity is not a binary, but a continuum. It is not the case that Herman Melville is canonical but Hamlin Garland is not. It is that Melville is more canonical than Hamlin Garland, and that Garland is more canonical than James Wellesley Gally. While I imagine that nearly every scholar of nineteenth-century US literature would agree with the hierarchy of canonicity I presented in the previous sentence (assuming they do not adopt the binary view), such comparisons are not naturally recurring residua of literary scholarship.

As a consequence of its structural incompleteness, the most fruitful technique for the empirical study of the literary canon has been to identify influential proxies of canonicity, such as literary anthologies and bibliographies, and study the canons they construct. Large language models (LLMs) offer another possible proxy, which this essay operationalizes and evaluates.

One of Guillory's points about the structural incompleteness of the canon is that the private judgments of actors in the social systems involved in canonization (e.g., the academy) influence its construction even when they those judgments are not explicitly recorded. Syllabi do not indicate which authors a scholar decided not to assign. But that information would be highly informative for the present question.

### Main point

Empirical studies of canonicity benefit from the use of LLMs as an additional proxy. As with Norton Anthologies or the MLAIB, we should not take them as statements of the canon, but additional representations thereof. They differ in important ways from other canon proxies. For example, the LLM canons rate female authors as more canonical than male authors [TK TEST]. 

## Method

Beginning with lists of US authors and works seeded from data released from the MLA International Bibliography (MLAIB) for another research project, I ask multiple LLMs to choose which of a given pair of authors or works is more canonical from the perspective of a professor of American literatures. LLMs compare authors to authors and works to works.

Seeding the data from the MLAIB is important for multiple reasons. First, by using MLAIB records, the authors and works have preexisting rankings of scholarly attention. More scholars write about Herman Melville than Hamlin Garland, and more write about Hamlin Garland than James Wellesley Gally. It makes very little sense to ask whether Melville is more canonical than Gally, but it makes slightly more sense to ask whether Melville is more canonical than Garland. Thus, MLAIB counts are used to determine the pairings.

TK more technical explanation.

## Objections

General objections to the use of LLMs (ethical)

Hallucinations are real. How they are mitigated in this application.



## Debates in DH proposal

How do large language models (LLMs) rank the US literary canon? Empirical studies of literary canons have long relied on a variety of proxies for canonicity such as selections for literary anthologies, and recognition in disciplinary resources like the MLA
 International Bibliography (MLAIB). However, the first objection to quantitative analyses of canonicity (besides the canon itself) has always been that any given proxy is inadequate to the problem of canonicity as such. So, the strategy has been to collect
 and compare multiple proxies, none of which can be adequate to the question. LLMs offer yet another proxy with a set of effects that are at once similar to other proxies for the literary canon, but dissimilar in the possible ramifications of their canons.
 Starting with MLAIB data about canonical authors and works of US literature, this project asks many different LLMs to compare the canonicity of pairs of authors and texts, and aggregates their responses in order to understand different LLMs' canons. This essay
 will most closely connect to the area of "generative practices" in the CFP, especially the relationship between the cultural record (anthologies, bibliographies) with synthetic cultural data (LLM approximations thereof). The interesting tension in this case
 is that any given proxy of the canon is always already incomplete and contested, and, in certain respects, LLM rankings can be more responsive to contemporary concerns than aggregations that weight past and present selections equally. (For instance, LLMs correctly
 place Toni Morrison far more highly in the authorial rankings than other models of canonicity.) The essay compares different models' canons, and discusses their effects on the representation of US literature in their weights. A proof-of-concept demo for this
 project is available here: https://fredner.org/lit-elo/
