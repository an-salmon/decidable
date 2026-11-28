# Quantified set constructors with equality

**Decision problem.** Over the sets of ZF, decide sentences
$\forall\bar x\,\exists\bar y\,\theta$ where $\theta$ is a Boolean combination
of equations between terms. The constructors are the empty set, explicit
finite braces, and the Kuratowski ordered pair. Membership is available in
the background set theory only. For example, $\exists y\;(X=\{a,y\})$
expresses that $a$ belongs to $X$ and $X$ has at most two elements.

## Reduction

Expand ordered pairing into braces. Take $k$ to be the maximum of 2 and the
largest brace arity in the sentence. Describe a set by exposing its elements
whenever it has at most $k$ of them, stopping at larger sets and using those
as labels. By set induction every such description is finite. Equality of
descriptions uses unordered children with duplicates removed and respects
repeated occurrences of the same label.

Let $H_{k+1}$ consist of the well-founded sets of size at most $k+1$ at
every node of their membership tree. Both this structure and the ZF universe
have infinitely many labels for the chosen language. For example, distinct
sets of $k+1$ singleton iterates of the empty set provide such labels in
$H_{k+1}$. Match two finite tuples by renaming their labels injectively.
This preserves all term equations. A match extends to a new value on
either side by copying its description and matching any fresh labels.
Induction on formulas therefore transfers truth between the two structures
for the constructor language of the input. The extra unit in $k+1$ supplies
values that cannot be produced by a brace in that language.

Translate a brace value into its membership definition in $H_{k+1}$ and
apply Jeřábek's uniform algorithm for hereditarily bounded sets. This also
gives decidability with unrestricted quantifier alternation. The label
argument above supplies the reduction from the ZF universe.
[Jeřábek, *The theory of hereditarily bounded sets*, §§2–3](https://users.math.cas.cz/~jerabek/papers/hered-bounded.pdf)

## Complexity for the two-block prefix

With explicitly written constructor arguments, validity is $\Pi^P_2$-hard:
replace each Boolean variable in a universal–existential quantified Boolean
formula by a test for equality to the empty set.

An upper bound is the complement of nondeterministic double-exponential
time. Negate the input, giving an existential–universal prefix. Flatten
constructor terms using fresh universally quantified value variables $w$,
and guard the matrix by the implication “if all constructor definitions
hold, then the flattened matrix holds.” Each constructor definition is
universal, expressing that the members of $w$ are exactly its listed
arguments. These definitions have unique solutions in $H_{k+1}$. Moving
their quantifiers out of the antecedent adds a final existential block.
Sharing subterm names keeps the translation polynomial in input size,
including for nested ordered pairs. The translated counterexample sentence
has three blocks, and the arity bound is at most linear in input length.
The three-block bound in Theorem 3.13 therefore gives the stated upper bound.
These arguments leave a gap between the bounds for the two-block problem.
[Jeřábek, Theorem 3.13](https://users.math.cas.cz/~jerabek/papers/hered-bounded.pdf)
