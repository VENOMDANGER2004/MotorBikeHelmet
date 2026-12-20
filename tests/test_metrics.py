import pytest

from evaluation.report import measure
from evaluation.road_report import counts


def test_one_to_one_with_missed_wrong_and_duplicate_predictions():
    a = [0,0,20,20]
    b = [50,50,70,70]
    gt = {1:[(a,'helmet'),(b,'no_helmet')], 2:[(b,'helmet')]}
    predictions = {1:[{'bbox':box,'class':'helmet','confidence':score}
                      for box,score in [(a,.9),(a,.8),(b,.7)]]}
    ap, events = measure(predictions,gt)
    assert ap[0] == pytest.approx(51/101)
    assert ap[1] == 0
    assert [hit for _,hit in events] == [True,False,False]


def test_localization_matches_and_class_penalties_are_distinct():
    box = [1,1,40,40]
    det = [{'box':box,'label':1,'confidence':.9}]
    targets = [(0,box)]
    assert counts(det,targets,[]).tolist() == [1,0,0]
    assert counts(det,targets,[],0).tolist() == [0,0,1]
    assert counts(det,targets,[],1).tolist() == [0,1,0]
    assert counts(det,[],[box]).tolist() == [0,0,0]


def test_zoom_supports_once_and_retains_review_flag():
    from MotorBikeHelNoHelDetect import merge_zoom
    box = [1,1,11,11]
    full = [{'bbox': box, 'class':'helmet', 'confidence':.18, 'review':True}]
    tile = [{'box':box, 'scores':[.9,.01]}, {'box':[30,5,40,15], 'scores':[.05,.84]}]
    out = merge_zoom(full, [tile,tile])
    assert len(out) == 2
    assert out[0]['confidence'] == pytest.approx(.36)
    assert full[0]['confidence'] == .18
    assert out[1]['class'] == 'no_helmet' and out[1]['review']
