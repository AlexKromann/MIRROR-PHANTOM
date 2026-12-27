from copy import deepcopy
import json
import pytest
from src.mirror_phantom.synthetic import run
from src.mirror_phantom.schema import document,make_scenario,loads

def fixture():
    stream,rows=run(15)
    return document("a"*64,[make_scenario("private","synthetic_measurement",stream,rows,"b"*64)])

def test_schema_roundtrip_and_unavailable_semantics():
    d=fixture()
    assert loads(json.dumps(d))==d
    r=d["scenarios"][0]["records"][0];assert r["observers"]["gmo10"]["alarm"] is None
    d["scenarios"][0]["records"][0]["observers"]["gmo10"]["alarm"]=False
    with pytest.raises(ValueError):loads(json.dumps(d))

def test_schema_rejects_count_truth_and_invalid_json():
    d=fixture()
    for mutate in (lambda a:a["scenarios"][0]["metrics"].update(total=1),
                   lambda a:a["scenarios"][0].update(evaluation_truth=[]),
                   lambda a:a.update(schema_version="other"),
                   lambda a:a["scenarios"][0]["records"][1].update(processing_ns=0)):
        b=deepcopy(d);mutate(b)
        with pytest.raises(ValueError):loads(json.dumps(b))
    with pytest.raises(ValueError):loads('{"x":NaN}')
