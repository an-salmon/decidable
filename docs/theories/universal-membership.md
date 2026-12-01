# Universal set laws with membership

**Decision problem.** Does a universally quantified, quantifier-free Boolean
combination of set equations and membership tests hold for every assignment?
Terms use variables, the empty set, explicit finite braces, and Kuratowski
ordered pairs. The background assumptions are Extensionality, Foundation, and
the existence of each explicitly enumerated finite set. The same decision
procedure applies over ZF.

For example, $\{x,y\}=\{x,z\}\Rightarrow y=z$ holds for all sets. The proposed
law $x\in y\land y\in z\Rightarrow x\in z$ fails already at
$x=\varnothing$, $y=\{x\}$, $z=\{y\}$.

## Counterexample procedure

Name each input subterm and expand each ordered pair into singleton and
doubleton nodes, reusing names for its arguments. Guess an equality partition
of the names and a membership graph on the resulting classes, with edges
pointing from members to containers. Accept a counterexample diagram if:

1. The graph is acyclic.
2. For every brace term, the incoming neighbors of its class are exactly
   the classes of the listed elements. The empty set has none.
3. Brace terms with the same set of argument classes occupy the same class.
4. The input matrix evaluates to false on the diagram.

Every actual counterexample yields such a diagram. Foundation excludes a
finite cycle because the set of its vertices would have no minimal member.
Conversely, realize an accepted diagram in topological order. Give each brace
class exactly its prescribed elements. Give each remaining class its prescribed
elements and one private tag. Choose distinct hereditarily finite tags of
the same rank greater than the number of classes. A constructed value with
a tag in its transitive closure has higher rank than the tags, and a tag-free
value has lower rank. Thus no tag is a named value. The private tags
distinguish the unconstrained classes, and condition 3 distinguishes brace
classes once their members have been realized. This supplies a hereditarily
finite counterexample even when the original variables range over all sets.

## Complexity

For ordinary explicit syntax of length $n$, the graph and partition require
$O(n^2)$ bits and can be checked in polynomial time. Hence validity is in
coNP. Propositional tautology reduces to validity by replacing each variable
$p_i$ with $x_i=\varnothing$. Empty and nonempty sets realize both Boolean
values independently, giving coNP-completeness.

For related small-witness methods in richer set languages, see
[Formative processes with applications to the decision problem in set theory, Part II](https://doi.org/10.1016/j.ic.2014.02.005).
