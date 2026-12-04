def test_application_smoke(qapp):
    from cardiac_cta.app import smoke_test

    assert smoke_test() == 0
