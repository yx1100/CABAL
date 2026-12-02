"""Write the five one-vs-rest Werewolf role scenarios in BIRD's dataset format."""
import json, os, sys

SCENARIO = ("In a nine-player Werewolf game with 3 werewolves, 1 seer, 1 witch, 1 hunter and "
            "3 villagers, the hidden role of one target player is judged only from the public "
            "game record: day speeches, last words, votes, eliminations and announced deaths. "
            "Players may lie about their roles, and a death announcement does not reveal the "
            "dead player's role. Every factor and every factor value must describe one concrete "
            "behaviour of the target player that can be checked directly in that game's public "
            "record, for example which role the target claims, which check results the target "
            "reports, whom the target votes for or accuses, whether another player counter-claims "
            "the target's role, or what the target says in last words. A value must not rely on "
            "information that stays hidden during the game or is revealed only after it ends, "
            "such as a player's true role or a later confirmation.")
ROLES = {"werewolf": "a werewolf", "seer": "the seer", "witch": "the witch",
         "hunter": "the hunter", "villager": "a villager"}

if __name__ == "__main__":
    rows = [{"role": role, "scenario": SCENARIO,
             "statement": f"The target player is {name}.",
             "opposite_statement": f"The target player is not {name}.",
             "additional_sentences": []} for role, name in ROLES.items()]
    json.dump(rows, open(os.path.join(sys.argv[1], "werewolf_roles.json"), "w"), indent=1)
