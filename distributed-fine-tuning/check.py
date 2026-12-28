"""Local checks without torch or cluster access."""
from examples import dataset, shard, CASES
import render
import os

train, test = dataset()
assert len(train) == 2560 and len(test) == 12 and len(set(train)) == 2560
assert not any(s in txt for variants in CASES.values() for s in variants[3:] for txt, _ in train)
for w in [1, 2, 4]:
    for step in range(80):
        seen = [x for m in range(4//w) for r in range(w) for x in train[shard(step, m, r, w)]]
        assert seen == train[step*32:(step+1)*32]
for mode, count in [('probe',2), ('single',1), ('dual',2), ('quad',4)]:
    j = render.job(mode)
    assert j['spec']['trainer']['numNodes'] == count
    assert j['spec']['trainer']['resourcesPerNode']['limits']['nvidia.com/gpu'] == '1'
os.environ.update(PVC="test", IMAGE="localhost/image:v1")
pod = {"spec":{"containers":[{"name":"node", "image":"upstream"}]}}
job = {"name":"node","template":{"spec":{"template":pod}}}
source = {"apiVersion":render.API, "spec":{"mlPolicy":{"torch":{}}, "template":{"spec":{"replicatedJobs":[job]}}}}
assert render.trainer(source["spec"])[1]["image"] == "upstream"
rt = render.runtime(source)
tpl, c = render.trainer(rt["spec"])
assert c["image"] == "localhost/image:v1" and c["env"][-1]["valueFrom"]["fieldRef"]["fieldPath"] == "spec.nodeName"
assert tpl["metadata"]["labels"] == tpl["spec"]["affinity"]["podAntiAffinity"]["requiredDuringSchedulingIgnoredDuringExecution"][0]["labelSelector"]["matchLabels"]
print("OK. Data split, rank partitions, job sizes and runtime rendering passed.")
