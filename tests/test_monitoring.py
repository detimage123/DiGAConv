from digaconv.monitoring import EarlyStopping


def test_early_stopping_counts_validation_checks_and_minimum_epochs():
    monitor=EarlyStopping(patience=2,min_delta=.01,min_epochs=10)
    assert not monitor.update(1.,1)
    assert not monitor.update(.995,5)
    assert monitor.bad_checks==1
    assert monitor.update(.994,10)
    assert not monitor.update(.98,15)
    assert monitor.bad_checks==0


def test_early_stopping_resume_matches_uninterrupted_decision():
    continuous=EarlyStopping(patience=3,min_delta=.01)
    for epoch,loss in enumerate([1.,.8,.795],1):
        continuous.update(loss,epoch)
    resumed=EarlyStopping(patience=3,min_delta=.01)
    resumed.load_state_dict(continuous.state_dict())
    for epoch,loss in [(4,.794),(5,.793)]:
        assert resumed.update(loss,epoch)==continuous.update(loss,epoch)
        assert resumed.state_dict()==continuous.state_dict()
    assert resumed.bad_checks==3
