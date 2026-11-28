import json
import numpy as np

from digaconv.full_metrics import block_uqi,compare_gf2_full
from digaconv.metrics import summarize
from digaconv.serialization import json_ready
from digaconv.train import atomic_json


def test_undefined_metric_is_recorded_without_crashing_or_omitting_the_scene(tmp_path):
    invalid=block_uqi(np.ones((32,32)),np.ones((32,32)))
    assert np.isnan(invalid)
    rows=[{'D_lambda':.01,'D_s':.02,'QNR':.97},
          {'D_lambda':invalid,'D_s':.03,'QNR':invalid}]
    summary=summarize(rows)
    assert summary['D_lambda']['mean'] is None
    assert summary['D_lambda']['valid_count']==1
    assert summary['D_lambda']['sample_count']==2
    assert summary['D_lambda']['invalid_indices']==[1]
    assert not compare_gf2_full(summary)['D_lambda']['meets_target']
    report={'per_image':rows,'summary':summary}
    p=tmp_path/'metrics.json';atomic_json(p,report)
    stored=json.loads(p.read_text())
    assert stored['per_image'][1]['QNR'] is None
    assert 'NaN' not in p.read_text()
    json.dumps(json_ready(report),allow_nan=False)


def test_valid_summary_keeps_all_values_and_existing_mean_definition():
    summary=summarize([{'QNR':.9},{'QNR':.94}])
    assert np.isclose(summary['QNR']['mean'],.92)
