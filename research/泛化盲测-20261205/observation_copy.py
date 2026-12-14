"""Copy only the known Python object graph of a frozen player observation faster."""

import copy
from functools import lru_cache
from types import SimpleNamespace
from unittest.mock import patch

from kakuna_observation import LiveTurn
from metamon.backend.replay_parser.forward import SimProtocol
from metamon.backend.replay_parser.replay_state import (
    Action, Boosts, Move, ParsedReplay, Pokemon, Subturn, Turn,
)
from metamon.env.metamon_battle import MetamonBackendBattle
from metamon.interface import (
    OpponentMoveObservationSpace, TokenizedObservationSpace,
    UniversalMove, UniversalPokemon, UniversalState,
)
from poke_env.environment import AbstractBattle


_MISSING = object()
_ATOMIC = {type(None), bool, bytes, float, int, str}
_DICTIONARY_OBJECTS = {
    Action, Boosts, LiveTurn, OpponentMoveObservationSpace, ParsedReplay, Pokemon,
    SimProtocol, Subturn, TokenizedObservationSpace, Turn,
    UniversalMove, UniversalPokemon, UniversalState,
}


@lru_cache(maxsize=512)
def _move_template(name, generation):
    return Move(name=name, gen=generation)


def clone(value, memo=None):
    """Preserve aliases, cycles, and the released Move deep-copy behavior."""
    kind = type(value)
    if kind in _ATOMIC:
        return value
    if memo is None:
        memo = {}
    address = id(value)
    existing = memo.get(address, _MISSING)
    if existing is not _MISSING:
        return existing

    if kind is dict:
        result = {}
        memo[address] = result
        for key, item in value.items():
            result[key if type(key) in _ATOMIC else clone(key, memo)] = clone(item, memo)
    elif kind is list:
        result = []
        memo[address] = result
        result.extend(clone(item, memo) for item in value)
    elif kind is Move:
        # Stock deepcopy makes a fresh dex-backed Move and carries forward PP only.
        result = copy.copy(_move_template(value.name, value.gen_))
        result.pp = result._current_pp = value.pp
        memo[address] = result
    elif kind in _DICTIONARY_OBJECTS or kind is MetamonBackendBattle:
        result = object.__new__(kind)
        memo[address] = result
        result.__dict__.update(clone(vars(value), memo))
        if kind is MetamonBackendBattle:
            for name in AbstractBattle.__slots__:
                item = getattr(value, name, _MISSING)
                if item is not _MISSING:
                    setattr(result, name, clone(item, memo))
    else:
        return copy.deepcopy(value, memo)
    return result


def install(stack):
    import kakuna_observation
    import neural_tree_actor

    stack.enter_context(patch.object(neural_tree_actor, 'deepcopy', clone))
    local_copy = SimpleNamespace(copy=copy.copy, deepcopy=clone)
    stack.enter_context(patch.object(kakuna_observation, 'copy', local_copy))
