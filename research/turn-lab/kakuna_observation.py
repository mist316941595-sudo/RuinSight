"""Encode official player-channel packets for the released Kakuna observation and action spaces."""
import copy
import json
import logging
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
np.__dict__.setdefault("bool", np.bool_)
import metamon.backend.replay_parser
from metamon.backend.replay_parser.replay_state import Turn
from metamon.env.metamon_battle import MetamonBackendBattle
from metamon.interface import (UniversalAction, UniversalState, TokenizedObservationSpace, consistent_pokemon_order,
                               get_action_space, get_observation_space, get_reward_function)
from metamon.tokenizer import get_tokenizer
from orders import canonical


class LiveTurn(Turn):
    """Build the next native snapshot without traversing fields that it immediately drops."""
    def _snapshot(self, new_round):
        template = copy.copy(self)
        template.subturns = []
        if new_round:
            template.moves_1 = [None, None]
            template.moves_2 = [None, None]
            template.choices_1 = [None, None]
            template.choices_2 = [None, None]
            template.replacements_1 = []
            template.replacements_2 = []
        # The live protocol stores a detached copy at team preview and only reads its
        # members subsequently. Each turn still owns its own pair of roster lists.
        memo = {id(mon): mon for preview in (self.teampreview_1,self.teampreview_2)
                for mon in preview if mon is not None}
        return copy.deepcopy(template,memo)

    def create_next_turn(self):
        result = self._snapshot(True)
        result.turn_number += 1
        return result

    def create_subturn(self,force_switch):
        result = self._snapshot(False)
        result.is_force_switch = force_switch
        return result


class DecisionBattleView:
    """Memoize field conversions after parsing one request. Never crosses a decision."""
    def __init__(self, battle):
        self.battle = battle

    def __getattr__(self, name):
        value = getattr(self.battle, name)
        setattr(self, name, value)
        return value


class PacketObserver:
    reuse_view = False
    compact_turns = False

    def __init__(self, reuse_view=False, compact_turns=False):
        self.reuse_view = reuse_view
        self.compact_turns = compact_turns
        self.spec = SimpleNamespace(
            observation_space=TokenizedObservationSpace(
                base_obs_space=get_observation_space("OpponentMoveObservationSpace"),
                tokenizer=get_tokenizer("DefaultObservationSpace-v1"),
            ),
            action_space=get_action_space("DefaultActionSpace"),
            reward_function=get_reward_function("AggressiveShapedReward"),
        )
        self.slots = {}
        self.mask_repairs = 0
        self.fallbacks = 0
        self.revival_requests_recovered = 0
        self.forced_switch_requests_recovered = 0

    def observe(self,p):
        slot=p["slot"]
        if slot not in self.slots or self.slots[slot]["id"]!=p["game"]:
            b=MetamonBackendBattle("battle-gen9ou-"+str(p["game"]),["A","B"][p["seat"]],logging.getLogger("showdown"),False,9)
            if self.compact_turns:
                initial = b._mm_battle.turnlist[0]
                b._mm_battle.turnlist[0] = LiveTurn(**vars(initial))
            obs_space=copy.deepcopy(self.spec.observation_space)
            obs_space.reset()
            self.slots[slot]=dict(id=p["game"],battle=b,space=obs_space,state=None,action=None,history=[],step=0)
        s=self.slots[slot]
        for line in p["lines"]:
            if line.startswith("|"):
                parts=line.split("|")
                s["battle"].parse_message(parts)
                if parts[1]=="turn":
                    s["battle"]._mm_battle.turnlist=s["battle"]._mm_battle.turnlist[-2:]
        s["battle"].parse_request(p["req"])
        battle = DecisionBattleView(s["battle"]) if self.reuse_view else s["battle"]
        state=UniversalState.from_Battle(battle)
        obs=s["space"].state_to_obs(state)
        actions={}
        candidates = (UniversalAction.maybe_valid_actions(state) if self.reuse_view
                      else UniversalAction.definitely_valid_actions(state,battle))
        for act in candidates:
            order=act.to_BattleOrder(battle)
            if order is not None:
                index=self.spec.action_space.action_to_agent_output(state=state,action=act)
                actions[index]=order.message.removeprefix("/choose ")
        actions={j:m for j,m in actions.items() if canonical(m,p["req"]) in p["legal"]}
        if not actions:
            for j in range(13):
                act=self.spec.action_space.agent_output_to_action(state=state,agent_output=j)
                order=act.to_BattleOrder(battle)
                if order is None: continue
                cmd=order.message.removeprefix("/choose ")
                if canonical(cmd,p["req"]) in p["legal"]: actions[j]=cmd
            self.mask_repairs+=1
        if not actions and p["req"].get("forceSwitch"):
            # Preserve Kakuna's slot order even when the backend serializes a transient form as the
            # switch command, or when its available_switches list is empty during Revival Blessing.
            bench = [m for m in battle.team.values() if not m.active and m.fainted == battle.reviving]
            repaired = {}
            for j,mon in enumerate(consistent_pokemon_order(bench),4):
                cmd = canonical("switch "+mon.name,p["req"])
                if cmd in p["legal"]:
                    repaired[j] = cmd
            if repaired and max(repaired)<=8 and len(set(repaired.values()))==len(repaired)==len(p["legal"]):
                actions = repaired
                self.revival_requests_recovered += int(battle.reviving)
                self.forced_switch_requests_recovered += 1
        s["fallback"]=False
        if not actions:
            if not p["legal"]: raise ValueError("No legal command in official request")
            audit=os.environ.get("KAKUNA_TRANSPORT_AUDIT")
            if audit and self.fallbacks<5:
                detail=dict(packet=p,reviving=battle.reviving,forced=battle.force_switch,
                            roster=[[m.name,m.species,m.fainted,m.active] for m in battle.team.values()],
                            available=[m.name for m in battle.available_switches])
                (Path(audit)/f"{os.getpid()}-{self.fallbacks}.json").write_text(json.dumps(detail),encoding="utf-8")
            if self.fallbacks==0:
                dest=Path(os.environ["TURN_CACHE"])/"kakuna-mask-example.json"
                dest.write_text(json.dumps({"req":p["req"],"legal":p["legal"]},indent=2),encoding="utf-8")
            self.fallbacks+=1
            s["fallback"]=True
            actions[0]=p["legal"][0]
        mask=np.ones(13,dtype=bool)
        mask[list(actions)]=False
        obs["illegal_actions"]=mask
        rl2=np.zeros(14,dtype=np.float32)
        if s["state"] is not None:
            rl2[0]=self.spec.reward_function(s["state"],state)
            rl2[1+s["action"]]=1
        s["state"]=state
        return obs,rl2,actions
