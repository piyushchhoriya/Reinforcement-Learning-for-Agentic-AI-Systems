# Smoke test for state encoder
import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'rl'))
from state_encoder import encode_state

def ok(label, cond):
    print(f"{label}: {'OK' if cond else 'FAIL'}")

# Allowed labels (yours may differ; adjust if you used ints)
CONF = {"low","med","high"}
STEPS = {"s0_2","s3_4","s5p"}
SR = {"sr0_1","sr2_3","sr4p"}
QQ = {"q_low","q_med","q_high"}

# 1) Basic shape & determinism
obs = {"confidence":0.5,"steps":3,"sources_reviewed":2,"query":"Who invented the polio vaccine?"}
s1 = encode_state(obs)
s2 = encode_state(obs)
ok("Returns a 4-tuple", isinstance(s1, tuple) and len(s1)==4)
ok("Deterministic", s1 == s2)

# 2) Confidence boundaries
ok("conf 0.00 → low", encode_state({"confidence":0.00,"steps":0,"sources_reviewed":0,"query":"x"})[0]=="low")
ok("conf 0.33 → low", encode_state({"confidence":0.33,"steps":0,"sources_reviewed":0,"query":"x"})[0]=="low")
ok("conf 0.34 → med", encode_state({"confidence":0.34,"steps":0,"sources_reviewed":0,"query":"x"})[0]=="med")
ok("conf 0.66 → med", encode_state({"confidence":0.66,"steps":0,"sources_reviewed":0,"query":"x"})[0]=="med")
ok("conf 0.67 → high", encode_state({"confidence":0.67,"steps":0,"sources_reviewed":0,"query":"x"})[0]=="high")
ok("conf 1.00 → high", encode_state({"confidence":1.00,"steps":0,"sources_reviewed":0,"query":"x"})[0]=="high")

# 3) Steps binning
ok("steps 2 → s0_2", encode_state({"confidence":0.5,"steps":2,"sources_reviewed":0,"query":"x"})[1]=="s0_2")
ok("steps 3 → s3_4", encode_state({"confidence":0.5,"steps":3,"sources_reviewed":0,"query":"x"})[1]=="s3_4")
ok("steps 4 → s3_4", encode_state({"confidence":0.5,"steps":4,"sources_reviewed":0,"query":"x"})[1]=="s3_4")
ok("steps 5 → s5p",  encode_state({"confidence":0.5,"steps":5,"sources_reviewed":0,"query":"x"})[1]=="s5p")

# 4) Sources binning
ok("sources 1 → sr0_1", encode_state({"confidence":0.5,"steps":0,"sources_reviewed":1,"query":"x"})[2]=="sr0_1")
ok("sources 2 → sr2_3", encode_state({"confidence":0.5,"steps":0,"sources_reviewed":2,"query":"x"})[2]=="sr2_3")
ok("sources 4 → sr4p",  encode_state({"confidence":0.5,"steps":0,"sources_reviewed":4,"query":"x"})[2]=="sr4p")

# 5) Query quality returns a valid bin (we don't assert exact value here)
qq = encode_state({"confidence":0.5,"steps":0,"sources_reviewed":0,"query":"short"})[3]
ok("query_quality in allowed set", qq in QQ)

# 6) Missing-safe defaults (should not crash; should return bins from allowed sets)
qq_tuple = encode_state({})
ok("Missing-safe", 
   (qq_tuple[0] in CONF) and (qq_tuple[1] in STEPS) and (qq_tuple[2] in SR) and (qq_tuple[3] in QQ))

print("State example:", s1)











