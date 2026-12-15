import pytest
import numpy as np
import stim
import tesseract_decoder
from tesseract_decoder import bp, bp_sinter_compat

def test_bp_standalone():
    dem = stim.DetectorErrorModel("""
        error(0.1) D0
        error(0.2) D1 L0
    """)
    params = bp.BPParams()
    params.max_iter = 10

    decoder = bp.TesseractBpDecoder(dem, params)

    syndrome = np.array([True, False], dtype=bool)
    predictions = decoder.decode(syndrome)
    assert len(predictions) == 1
    assert not predictions[0]

def test_bp_sinter_compat():
    dem = stim.DetectorErrorModel("""
        error(0.1) D0
        error(0.2) D1 L0
    """)
    params = bp.BPParams()
    params.max_iter = 10

    factory = bp_sinter_compat.TesseractBpSinterDecoder(params)
    compiled = factory.compile_decoder_for_dem(dem=dem)

    shots = np.array([[0x01], [0x02]], dtype=np.uint8)
    predictions = compiled.decode_shots_bit_packed(bit_packed_detection_event_data=shots)

    assert predictions.shape == (2, 1)
    assert predictions[0, 0] == 0x00
    assert predictions[1, 0] == 0x01

def test_bp_osd_standalone():
    dem = stim.DetectorErrorModel("""
        error(0.1) D0
        error(0.2) D1 L0
    """)
    params = bp.BPParams()
    params.max_iter = 10

    decoder = bp.TesseractBpDecoder(dem, params)
    osd = decoder.create_osd_post_processor(osd_order=10, osd_weight=0)

    syndrome = np.array([True, False], dtype=bool)
    predictions = decoder.decode(syndrome, osd)
    assert len(predictions) == 1
    assert not predictions[0]

def test_bp_osd_sinter_compat():
    dem = stim.DetectorErrorModel("""
        error(0.1) D0
        error(0.2) D1 L0
    """)
    params = bp.BPParams()
    params.max_iter = 10

    factory = bp_sinter_compat.TesseractBpSinterDecoder(params, osd_order=10, osd_weight=0)
    compiled = factory.compile_decoder_for_dem(dem=dem)

    shots = np.array([[0x01], [0x02]], dtype=np.uint8)
    predictions = compiled.decode_shots_bit_packed(bit_packed_detection_event_data=shots)

    assert predictions[0, 0] == 0x00
    assert predictions[1, 0] == 0x01

def test_bp_more_than_64_observables():
    dem_str = "error(0.1)"
    for i in range(70):
        dem_str += f" D{i} L{i}"
    dem_str += "\n"
    dem = stim.DetectorErrorModel(dem_str)

    params = bp.BPParams()
    params.max_iter = 10

    factory = bp_sinter_compat.TesseractBpSinterDecoder(params)
    compiled = factory.compile_decoder_for_dem(dem=dem)

    num_det_bytes = (70 + 7) // 8
    shots = np.full((1, num_det_bytes), 0xFF, dtype=np.uint8)

    predictions = compiled.decode_shots_bit_packed(bit_packed_detection_event_data=shots)

    num_obs_bytes = (70 + 7) // 8
    assert predictions.shape == (1, num_obs_bytes)

def test_bp_osd_presets_and_multipass():
    dem = stim.DetectorErrorModel("""
        detector[{"measure_basis": "X"}] D0
        detector[{"measure_basis": "Z"}] D1
        error(0.1) D0 D1 L0
        error(0.01) D0
        error(0.02) D1 L0
        logical_observable L0
    """)
    shots = np.array([[0x03], [0x01]], dtype=np.uint8)

    for factory in [
        bp_sinter_compat.TesseractBpSinterDecoder.BpOsd(max_iter=10),
        bp_sinter_compat.TesseractBpSinterDecoder.BpOsdFast(max_iter=5),
        bp_sinter_compat.TesseractBpSinterDecoder.MultiPassBpOsd(max_iter=10),
        bp_sinter_compat.TesseractBpSinterDecoder.MultiPassBpOsdFast(max_iter=5),
    ]:
        compiled = factory.compile_decoder_for_dem(dem=dem)
        preds = compiled.decode_shots_bit_packed(bit_packed_detection_event_data=shots)
        assert preds.shape == (2, 1)
        assert preds[0, 0] == 0x01
        assert preds[1, 0] == 0x00

def _assert_unified_defaults(params):
    assert params.max_iter == 20
    assert params.normalization_factor == pytest.approx(0.75)
    assert params.osd_order == 10
    assert params.osd_weight == 2
    assert params.bp_reweight_mode == bp.BpReweightMode.Hard
    assert params.bp_mode == bp.BpMode.Full
    assert params.stop_at_convergence
    assert params.random_schedule
    assert params.bp_serial_schedule
    assert params.bp_simd_batch
    assert params.bp_merge_duplicates
    assert not params.bp_compaction
    assert params.osd_early_exit
    assert params.osd_col_truncation
    assert params.osd_partial_sort
    assert params.osd_truncation_factor == pytest.approx(1.2)
    assert not params.osd_cluster_decompose
    assert params.osd_bitpack


def test_bp_params_unified_defaults():
    _assert_unified_defaults(bp.BPParams())
    _assert_unified_defaults(bp.BPParams.Osd())
    assert bp.BPParams.Osd() == bp.BPParams()
    assert not bp.DEFAULT_MULTIPASS
    assert bp.DEFAULT_NUM_PASSES == 2
    assert bp.DEFAULT_OSD_ORDER == 10
    assert bp.DEFAULT_OSD_WEIGHT == 2
    assert bp.DEFAULT_MAX_ITER == 20
    assert bp.DEFAULT_BP_REWEIGHT_MODE == bp.BpReweightMode.Hard

    config = bp.MultiPassBpConfig()
    assert config.num_passes == 2
    assert config.soft_reweight
    _assert_unified_defaults(config.params)


def test_bp_params_explicit_overrides_round_trip():
    p = bp.BPParams.Osd(max_iter=7, osd_order=24, osd_weight=3)
    assert (p.max_iter, p.osd_order, p.osd_weight) == (7, 24, 3)

    p = bp.BPParams()
    p.bp_reweight_mode = bp.BpReweightMode.SoftLlr
    p.bp_mode = bp.BpMode.Wavefront
    p.bp_simd_batch = False
    p.bp_compaction = True
    p.bp_merge_duplicates = False
    p.bp_serial_schedule = False
    p.osd_col_truncation = False
    p.osd_partial_sort = False
    p.osd_cluster_decompose = True
    p.osd_bitpack = False
    assert p.bp_reweight_mode == bp.BpReweightMode.SoftLlr
    assert p.bp_mode == bp.BpMode.Wavefront
    assert not p.bp_simd_batch
    assert p.bp_compaction
    assert not p.bp_merge_duplicates
    assert not p.bp_serial_schedule
    assert not p.osd_col_truncation
    assert not p.osd_partial_sort
    assert p.osd_cluster_decompose
    assert not p.osd_bitpack
    assert p != bp.BPParams()

    for mode in [
        bp.BpReweightMode.Soft,
        bp.BpReweightMode.Hard,
        bp.BpReweightMode.NoReweight,
        bp.BpReweightMode.SoftLlr,
        bp.BpReweightMode.SoftLlrPure,
    ]:
        p.bp_reweight_mode = mode
        assert p.bp_reweight_mode == mode


def test_sinter_decoder_default_is_single_pass_bposd():
    factory = bp_sinter_compat.TesseractBpSinterDecoder()
    assert not factory.use_multipass
    assert factory.use_osd
    assert factory.num_passes == 2
    assert factory.osd_order is None
    assert factory.osd_weight is None
    _assert_unified_defaults(factory.params)
    _assert_unified_defaults(factory.effective_params())

    mp = bp_sinter_compat.TesseractBpSinterDecoder.MultiPassBpOsd()
    assert mp.use_multipass and mp.use_osd and mp.num_passes == 2
    assert mp.effective_params() == factory.effective_params()

    mono = bp_sinter_compat.TesseractBpSinterDecoder.BpOsd()
    assert not mono.use_multipass
    assert mono.effective_params() == factory.effective_params()


def test_sinter_decoder_osd_overrides_and_disable():
    params = bp.BPParams()
    params.max_iter = 10

    explicit = bp_sinter_compat.TesseractBpSinterDecoder(params, osd_order=0, osd_weight=0)
    eff = explicit.effective_params()
    assert (eff.max_iter, eff.osd_order, eff.osd_weight) == (10, 0, 0)

    no_osd = bp_sinter_compat.TesseractBpSinterDecoder(params, use_osd=False)
    assert no_osd.effective_params().osd_order == -1

    negative_order = bp_sinter_compat.TesseractBpSinterDecoder(params, osd_order=-1)
    assert negative_order.effective_params().osd_order == -1

    params_disabled = bp.BPParams()
    params_disabled.osd_order = -1
    assert bp_sinter_compat.TesseractBpSinterDecoder(params_disabled).effective_params().osd_order == -1

    mono = bp_sinter_compat.TesseractBpSinterDecoder(params, use_multipass=False, num_passes=1)
    assert not mono.use_multipass
    assert mono.num_passes == 1
    assert mono.multipass_decomposition == tesseract_decoder.MultipassDecomposition.Basis

    flagged = bp_sinter_compat.TesseractBpSinterDecoder(
        params, multipass_decomposition="basis-and-flag"
    )
    assert flagged.use_multipass
    assert flagged.multipass_decomposition == tesseract_decoder.MultipassDecomposition.BasisAndFlag

    with pytest.raises(ValueError):
        bp_sinter_compat.TesseractBpSinterDecoder(
            params, use_multipass=False, multipass_decomposition="basis-and-flag"
        )
    with pytest.raises(ValueError):
        bp_sinter_compat.TesseractBpSinterDecoder(params, multipass_decomposition="bad-mode")


def test_sinter_decoder_disabled_osd_decodes():
    dem = stim.DetectorErrorModel("""
        detector[{"measure_basis": "X"}] D0
        detector[{"measure_basis": "Z"}] D1
        error(0.1) D0 D1 L0
        error(0.01) D0
        error(0.02) D1 L0
        logical_observable L0
    """)
    shots = np.array([[0x03], [0x01], [0x00]], dtype=np.uint8)
    for use_multipass in [True, False]:
        for kwargs in [dict(use_osd=False), dict(osd_order=-1), dict()]:
            factory = bp_sinter_compat.TesseractBpSinterDecoder(
                bp.BPParams(), use_multipass=use_multipass, **kwargs
            )
            compiled = factory.compile_decoder_for_dem(dem=dem)
            preds = compiled.decode_shots_bit_packed(bit_packed_detection_event_data=shots)
            assert preds.shape == (3, 1)
            assert preds[0, 0] == 0x01
            assert preds[2, 0] == 0x00


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
