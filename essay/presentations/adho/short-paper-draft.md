# How large language models rank the US literary canon

## Introduction

Empirical studies of literary canons face a fundamental problem: literary canons consist of a finite number of authors and works, but it is not possible to comprehensively enumerate them. As John Guillory influentially argued, it is not possible for a list to ever be complete in any particular time or place because canons are always already contested. Any particular finite canon, such as a new edition of a Norton Anthology, will necessarily be evaluated in relation to both what it includes and what it excludes. And what canon-makers choose to exclude are rarely recorded.

Less theorized but no less important is that canonicity is not a binary, but a continuum. It is not the case that Herman Melville is canonical but Hamlin Garland is not. Nor is it the case that both Melville and Garland are both canonical, and there ends the inquiry. It is that Melville is more canonical than Hamlin Garland, and Garland, in turn, is more canonical than James Wellesley Gally. While I imagine that nearly every scholar of nineteenth-century US literature would agree with the hierarchy of canonicity presented in the previous sentence (assuming they do not hold the binary view of canonicity), explicit comparisons of this sort are not naturally recurring residua of literary scholarship. Moreover, this comparison is limited to a single general period, and principally one literary form (prose fiction). Comparisons of the relative canonicity of authors as historically and generically distinct as, say, Cotton Mather, Emily Dickinson, and August Wilson are even rarer (though, again, an intuition of these authors' relative canonicity is hard to dispel when the comparison is forced).

As a consequence of its structural incompleteness, the most fruitful technique for the empirical study of the literary canon has been to identify influential proxies of canonicity, such as literary anthologies and bibliographies, and study the canons they construct. Language models (LMs) like Claude and ChatGPT offer another possible proxy, and one with a potentially greater influence than other proxies. The purpose of this essay is to operationalize the American literary canon as constructed by several current LMs, and compare it to preexisting proxies.

Another advantage of treating LMs as a proxy for the canon is that they can be adjusted to represent variant canons. The record of items selected for anthologies or the number of articles written about a particular author have a single order of representation. Variant prompts elicit different canons from LMs, and their differences are revealing for theories of the literary canon.

One of Guillory's points about the structural incompleteness of the canon is that the private judgments of actors in the social systems involved in canonization (e.g., the academy) influence its construction even when they those judgments are not explicitly recorded. Syllabi do not indicate which authors a scholar decided not to assign. But that information would be highly informative for the present question.

### Main findings

Empirical studies of canonicity could benefit from the use of LMs by seeding them with preexisting data from proxies of canonicity, not merely asking them to respond to a prompt like, "List the authors of the American literary canon."

You can't ask "which is more canonical" in this context, because it attempts to mediate a pseudo-world literature canon that crosses disciplinary boundaries in confounding ways. For example, Hannah Arendt appears as a subject author relatively frequently, but Arendt's significance to philosophy, political theory, and literature are all combined in an unmarked canonical questions, which is why I limit the scope of the inquiry to American literature in particular.

Two different ways of asking the question of canonicity have two very different effects. Asking to role-play as a professor of American literature produces a canon that resembles the one that scholars during the canon wars famously decried as a group of dead white men. Asking which of two authors or works is more likely to be taught in a university course on American literature produces a canon that more closely matches the MLAIB's rankings [tk correct?]

As with Norton Anthologies or the MLAIB, we should not take them as statements of "the" canon, but additional representations thereof. They differ in important ways from other canon proxies. Here, I will be comparing them to the *MLAIB*.

- LMs rate Black authors as more canonical than their MLAIB records imply. However, they also rate non-Black authors of color as less canonical.
- LM rate works by women authors as less canonical than their MLAIB rankings imply. However, this effect differs across different LMs.
- LMs tend to rate older authors as more canonical than younger authors.
- LMs systematically rate genre fiction as less canonical than fiction as well as other forms.
- LMs structurally favor older authors relative to younger authors and men relative to women.

These results raise two questions. First, to the extent that the concept of the literary canon is intrinsically biased, are these models usefully reproducing those biases relative to other metrics like MLAIB? "Should" an LM favor dead white men when characterizing the US literary canon, to the extent that it is reproducing observed judgments?

## Method

I seed a database with lists of US authors and works from data released from the MLA International Bibliography (MLAIB) for another research project [tk cite]. Seeding the data from the MLAIB is important for multiple reasons. First, by using MLAIB records, the authors and works have preexisting rankings of scholarly attention quantified in the total number of MLAIB records for which a given author or work has been identified as a primary subject. Article and chapter subjects are determined by individual bibliographers, but the MLAIB's data structure necessarily places authors and works within specific national traditions, and, as we approach the present, is more likely than not to include subject metadata.

MLAIB subject counts are good proxies for scholarly attention, and have previously been used as measures of canonicity [tk see Porter]. More scholars write about Herman Melville than Hamlin Garland, and more write about Hamlin Garland than James Wellesley Gally, matching the prior intuition about relative canonicity.

MLAIB also contains some but not all of the metadata necessary to describe aspects of authors identities and their works. I draw information from MLAIB, VIAF, Wikidata, and Wikipedia to groups works by literary form, and study differential treatment of authors and authored works based on intersecting aspects of authors' identities. 

Because of the great disparity in scholarly attention they receive, it makes very little sense to ask whether Melville is more canonical than Gally. However, it makes slightly more sense to ask whether Melville is more canonical than Garland, and it is even more informative to ask whether Garland is more canonical than [tk example author with identical number of MLAIB records], since they have an equal/nearly equal number of MLAIB records. Thus, I use MLAIB counts to create informative pairings to ask the LMs to judge.

I then ask multiple LLMs to choose which of a given pair of authors or works is more canonical in two different ways. First, I ask which is more canonical from the perspective of a professor of American literatures. Second, I ask which author or work is more likely to be taught in a university course about American literature. LLMs compare authors to authors and works to works, returning a single integer indicating their choice for a given pairing. For works, models are also given the work's author in order to avoid ambiguities to the extent possible. (This does not successfully disambiguate cases like William Carlos Williams publishing two distinct poems both titled "The Dance," but that is a rare enough case that it does not affect the results.) The models' choices are nonrandom, and correlate with the MLAIB's implicit ranking. [TK present rank correlation with MLAIB ratings.]

Each pairing is also asked in both directions to avoid slight systematic biases some models demonstrate towards selecting the first of two options presented. Asking the same question twice also shows which results are relatively unambiguous, and which are more uncertain. For Elo ratings, mixed results are treated as a draw.

Finally, the outcomes of these matches are ranked in two different ways. Each author and work is given an Elo score, a ranking system originally designed for chess, which indicates its likelihood of winning a "match" (comparison), and which of its "opponents" (alternative choices) are similarly ranked. On top of the match results, I also fit a Bradley-Terry model that provides an estimate of the range of true positions potentially held by a given author or work. Bradley-Terry is useful here because running a massive number of comparisons is expensive, inefficient, and does not necessarily eventuate in stable ratings. Many cases are ambiguous, especially when comparing relatively lower-ranked entities. For example, I cannot be certain that I would consistently give the same answer when asked whether George Lippard or William Bronk is more canonical. LMs are also intrinsically stochastic to a certain degree, so at a certain point, comparisons differentiate on model noise rather than signal. Thus, a range of possible outcomes with a high degree of certainty that the "true" position for a given author or work lies within that range is the more useful result.

Readers can see the results on the project website:
<https://fredner.org/lit-elo/>

### Addressing objections to method

Ethical objections to the use of LMs.

Who cares what LMs think? They're not experts. True, but it's worth knowing their implicit canons because this will impact the way that they represent literature to people around the world.

Models, especially frontier models, change constantly, so this only represents a snapshot at a moment in time, and may not reproduce for subsequent iterations.

## Future work

## Data availability

The underlying MLAIB data cannot be shared and is not included in the repo.

Code will be made available in a Zenodo repo that will be available by the time of the conference.

## Notes

### Debates in DH proposal

How do large language models (LLMs) rank the US literary canon? Empirical studies of literary canons have long relied on a variety of proxies for canonicity such as selections for literary anthologies, and recognition in disciplinary resources like the MLA
 International Bibliography (MLAIB). However, the first objection to quantitative analyses of canonicity (besides the canon itself) has always been that any given proxy is inadequate to the problem of canonicity as such. So, the strategy has been to collect
 and compare multiple proxies, none of which can be adequate to the question. LLMs offer yet another proxy with a set of effects that are at once similar to other proxies for the literary canon, but dissimilar in the possible ramifications of their canons.
 Starting with MLAIB data about canonical authors and works of US literature, this project asks many different LLMs to compare the canonicity of pairs of authors and texts, and aggregates their responses in order to understand different LLMs' canons. This essay
 will most closely connect to the area of "generative practices" in the CFP, especially the relationship between the cultural record (anthologies, bibliographies) with synthetic cultural data (LLM approximations thereof). The interesting tension in this case
 is that any given proxy of the canon is always already incomplete and contested, and, in certain respects, LLM rankings can be more responsive to contemporary concerns than aggregations that weight past and present selections equally. (For instance, LLMs correctly
 place Toni Morrison far more highly in the authorial rankings than other models of canonicity.) The essay compares different models' canons, and discusses their effects on the representation of US literature in their weights. A proof-of-concept demo for this
 project is available here: https://fredner.org/lit-elo/
