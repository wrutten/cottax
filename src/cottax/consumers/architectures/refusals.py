'''
Why an architecture is refused: a top the model does not hold or that is no problem, two problems sharing a body
with neither inside the other, what it would fold combining as another kind, a model
already nested; and two closures bound at one name. Why a `Combine`, a `Split` or an `Extract` is refused,
and why a cut rule is. Why a problem is no implicit model is its language's.
'''

from ...core import Label, Violation


class TopUnbound(Violation):
    top : str
    error    = KeyError
    template = ('{top} is no node of the model: the top is a problem the model declares -- '
                'declare it with the rest, or name the slot it is in')


class TopNotAProblem(Violation):
    top : str
    error    = ValueError
    template = '{top} is not a problem: an architecture resolves what lies under a problem'


class NotCombinable(Violation):
    problem      : str
    kind         : str
    architecture : str
    into         : str
    error    = ValueError
    template = ('{problem} combines as {kind}, and {architecture} combines it into {into}: '
                'only what combines as one kind is combined')


class BodyShared(Violation):
    one    : str
    two    : str
    body   : str
    remedy : str
    error    = ValueError
    template = '{one} and {two} share the body {body}: one solve written as two -- {remedy}'


class NestedAlready(Violation):
    pairs : tuple
    error    = ValueError
    template = ('{pairs!r} already nested: an architecture places every problem itself, '
                'over a model with no nesting -- `Unnest` first, or start from the model')


class ClosuresCollide(Violation):
    names : tuple
    error    = ValueError
    template = ('two closures bound at {names!r}: the `At` names two groups alike -- '
                'one closure per cycle under `AtFirstMember`: cut it as one group, or write an `At` naming them apart')




class NothingToCombine(Violation):
    error    = ValueError
    template = 'combine(): fewer than two nodes, so nothing to combine'

class NodeTwice(Violation):
    nodes : tuple
    error    = ValueError
    template = 'combine(): {nodes!r} names a node twice'

class NotAddable(Violation):
    kind : str
    error    = TypeError
    template = ('combine(): nothing answers a join of {kind}, so no two of them can be folded '
                '-- a kind folds where its `ModelReading` answers `join`')

class NotOfKind(Violation):
    nodes : tuple
    kind  : str
    found : str
    error    = TypeError
    template = ('combine({kind}): {nodes!r} is {found}, and a fold is well-defined over '
                'one kind only')

class CarriesAttributes(Violation):
    node       : object
    attributes : tuple[str, ...]
    error    = TypeError
    template = ('combine(): {node!r} carries {attributes}, and what two nodes carry has no join '
                '-- take it off first')

class FoldsDriven(Violation):
    nodes : tuple
    error    = TypeError
    template = ('{nodes} carry a driver: which algorithm answers a join is not read off the two, '
                'so a fold is of conditions -- `Undrive` them, combine, then drive the fold')

class NestedInFold(Violation):
    inner : tuple
    outer : tuple
    error    = ValueError
    template = ('combine(): {inner!r} in {outer!r} has both ends in the fold, which would lose '
                'that nesting -- `Unnest` it first')

class ParentsDiffer(Violation):
    nodes   : tuple
    parents : tuple
    error    = ValueError
    template = ('combine(): {nodes!r} are nested in {parents!r} (None: in nothing), and a fold '
                'is nested where all of them are -- `Nest` or `Unnest` them alike first')


class NothingExtracted(Violation):
    error    = ValueError
    template = 'extract(): no place, so nothing to take'

class PlaceTwice(Violation):
    places : tuple
    error    = ValueError
    template = 'extract(): {places!r} names a place twice'

class SplitsNoCondition(Violation):
    node  : object
    found : str
    error    = TypeError
    template = '{node!r} is a {found}, and only a condition node is taken apart'

class NotSplittable(Violation):
    node : object
    kind : str
    error    = TypeError
    template = ('{node!r} states a {kind}, which nothing takes apart -- a kind is taken apart '
                'where its `ModelReading` answers `atoms`')

class SplitsCarrying(Violation):
    node    : object
    carried : tuple[str, ...]
    error    = TypeError
    template = ('{node!r} carries {carried}, and which piece would carry it is not read off the '
                'node -- `Undrive` it, or take the attribute off, first')

class SplitsDetermined(Violation):
    node     : object
    unknowns : tuple
    error    = ValueError
    template = ('{node!r} determines {unknowns!r}, and taking it apart moves no unknown -- '
                '`Undetermine` it, take it apart, then determine the pieces')

class SplitsNested(Violation):
    node  : object
    pairs : tuple
    error    = ValueError
    template = ('{node!r} is an end of the nesting {pairs!r}, and taking it apart decides no '
                'nesting -- `Unnest` it first')

class NothingToSplit(Violation):
    node : object
    error    = ValueError
    template = '{node!r} states one piece, so there is nothing to take apart'

class NotReadInside(Violation):
    node   : object
    places : tuple
    error    = ValueError
    template = ('extract(): {node!r} reads {places!r} nowhere inside, and what is extracted is '
                'stated over places the node reads inside')

class LeavesNothing(Violation):
    node : object
    error    = ValueError
    template = ('extract(): every place {node!r} reads inside is taken, so nothing would be left '
                'at it')

class Straddles(Violation):
    node  : object
    piece : str
    taken : tuple
    left  : tuple
    error    = ValueError
    template = ('extract(): {piece} of {node!r} is over {taken!r}, taken, and {left!r}, left, and '
                'a piece moves whole -- take all of them or none, or `Split` the node and '
                '`Combine` its pieces as wanted')


class OrderMismatch(Violation):
    order : tuple
    nodes : tuple
    error    = ValueError
    template = ('gauss_seidel: the order {order!r} does not name the nodes {nodes!r} exactly '
                'once each -- an order sweeps one cycle, and one per cycle is `ByName`')


class CycleTooLarge(Violation):
    size  : int
    limit : int
    error    = ValueError
    template = ('{size} nodes on one cycle is beyond the exact order search (limit {limit}): '
                'raise `GaussSeidelMinimal(limit=)`, or hand `GaussSeidelOrdered` an order')


class KeyRepeats(Violation):
    keys : tuple
    error    = ValueError
    template = 'by_name: {keys!r} each key more than one rule'


class NoRule(Violation):
    nodes : tuple
    error    = ValueError
    template = ('no rule keyed by a node of {nodes!r}: key one, `NoCuts()` to leave it '
                'alone, or use the one rule alone for every cycle')


class SeveralRules(Violation):
    keyed : tuple
    error    = ValueError
    template = ('several rules keyed on one cycle, by {keyed!r}: cycles are disjoint, so '
                'one key lies on one')


# ---------------------------------------------------------------- the parts of a partition


class NotInGraph(Violation):
    part  : str
    names : tuple
    error    = KeyError
    template = ('{part} lists {names!r}, which the graph does not hold -- a part lists '
                'the declared model\'s nodes and places')


class TopClaimed(Violation):
    part : str
    top  : str
    error    = ValueError
    template = ('{part} lists the top {top}: the top is what no part claims -- list the '
                'conditions beside it instead, and the unknowns it gives up')


class ClaimedTwice(Violation):
    node  : str
    parts : tuple
    error    = ValueError
    template = ('{node} is listed by {parts!r}: a model, a condition and a part\'s name '
                'belong to one part -- list it once, or leave it to the remainder')


class ListedAsWrongKind(Violation):
    part   : str
    node   : str
    listed : str
    found  : str
    error    = TypeError
    template = ('{part} lists {node} among its {listed}, and it is a {found} -- models are '
                'function nodes, conditions condition nodes')


class PartNameTaken(Violation):
    part : str
    error    = ValueError
    template = ('{part} names a node the part does not list: its problem lands on a new '
                'name or on one of its conditions -- rename the part')


class PartNested(Violation):
    part  : str
    pairs : tuple
    error    = ValueError
    template = ('{part} holds nesting {pairs!r}: the parts are listed unnested -- `Unnest` '
                'first, or start from the declared model')


class UnknownOwnedElsewhere(Violation):
    part    : str
    unknown : str
    owner   : str
    error    = ValueError
    template = ('{part} lists the unknown {unknown}, owned by {owner}: a part takes the '
                'top\'s unknowns, or owns those its conditions own inside -- list it '
                'with the part holding its owner')


class PartHasObjective(Violation):
    part      : str
    condition : str
    top       : str
    error    = ValueError
    template = ('{part} lists {condition}, which states an objective, and a CO part '
                'minimises its discrepancy alone -- list {condition} with the remainder, '
                'under {top}; its models may stay in the part, their output then a target')


class LocalInTop(Violation):
    top      : str
    relation : str
    part     : str
    error    = ValueError
    template = ('{top} states {relation}, whose unknowns are all {part}\'s: the top would '
                'hold it over unknowns it gave up -- declare it as a requirement beside '
                '{top}, and list it with {part}')


class RemainderNotEmpty(Violation):
    left : tuple
    error    = ValueError
    template = ('{left!r} claimed by no part, and the architecture has no master: the parts '
                'claim every condition and every model on a cycle or between two parts, and the '
                'remainder holds linking unknowns, and models that run before or after them, '
                'alone -- list them with a part; an objective declared as a sum is declared '
                'as terms, one beside each part')


class PartStatesNothing(Violation):
    part : str
    error    = ValueError
    template = ('{part} lists no condition its problem is built from (one owning nothing, '
                'or some of its unknowns) -- list its requirements with it')


class PartOwnsNothing(Violation):
    part : str
    error    = ValueError
    template = ('{part} owns nothing, its link cut\'s copies included, so it has nothing to '
                'decide -- list an unknown with it, or its nodes with the remainder')


class PartReadsOutside(Violation):
    part      : str
    encloser  : str
    places    : tuple
    producers : str
    error    = ValueError
    template = ('in {part}, {encloser} holds {places!r}, which nothing in the part produces '
                '({producers}), so no unknown of the part moves it -- list the producers '
                'with the part, or the condition with the remainder')


class PartOffCycle(Violation):
    part     : str
    encloser : str
    unknowns : tuple
    error    = ValueError
    template = ('in {part}, nothing {encloser} holds depends on {unknowns!r}: no cycle -- '
                'list the models computing what it holds from them')


# ---------------------------------------------------------------- a distributed preset


class ChoiceMissing(Violation):
    preset : str
    choice : str
    error    = TypeError
    template = ('{preset} relaxes its links and was handed no {choice} -- hand one in, with '
                'its body: `{choice}=Penalising(phi)`')


class NoParameters(Violation):
    preset : str
    error    = TypeError
    template = ('{preset}\'s outer problem determines what its relaxing\'s penalty holds fixed, '
                'and the relaxing holds nothing fixed -- hand it the multipliers and weights: '
                '`Penalising(phi, (w, v))`')


class NoPart(Violation):
    preset : str
    count  : int
    error    = ValueError
    template = ('{preset} optimises one part inside the system\'s analysis, and was handed '
                '{count} -- list one part')


class PartCoupledInside(Violation):
    part  : str
    cycle : tuple
    error    = ValueError
    template = ('{part}\'s own models couple ({cycle!r}), and the part is given nothing to '
                'place them inside its problem (plan R16) -- give it an architecture that nests '
                'nothing (`inside=SAND`), close that cycle before, or list the coupled models '
                'in separate parts')


class PartNestsInside(Violation):
    part   : str
    nested : tuple
    error    = ValueError
    template = ('{part}\'s `inside` architecture nests ({nested!r}) inside it, which a preset '
                'cannot yet place among the parts (plan R36) -- give it one that nests nothing '
                '(SAND)')


__all__ = ['TopUnbound', 'TopNotAProblem', 'NotCombinable', 'BodyShared', 'NestedAlready', 'ClosuresCollide',
           'NothingToCombine', 'NodeTwice', 'NotAddable', 'NotOfKind', 'CarriesAttributes', 'FoldsDriven', 'NestedInFold', 'ParentsDiffer',
           'NothingExtracted', 'PlaceTwice', 'SplitsNoCondition', 'NotSplittable', 'SplitsCarrying',
           'SplitsDetermined', 'SplitsNested', 'NothingToSplit', 'NotReadInside', 'LeavesNothing',
           'Straddles',
           'OrderMismatch', 'CycleTooLarge', 'KeyRepeats', 'NoRule', 'SeveralRules',
           'NotInGraph', 'TopClaimed', 'ClaimedTwice', 'ListedAsWrongKind', 'PartNameTaken',
           'PartNested', 'UnknownOwnedElsewhere', 'PartHasObjective', 'LocalInTop',
           'RemainderNotEmpty', 'PartNestsInside', 'PartStatesNothing', 'PartOwnsNothing', 'PartReadsOutside',
           'PartOffCycle', 'ChoiceMissing', 'NoParameters', 'NoPart', 'PartCoupledInside']
