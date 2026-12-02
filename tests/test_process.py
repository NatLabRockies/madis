"""Regression tests for regular observation sampling."""

import numpy as np
import pandas as pd
import pytest

from madis.process import MadisProcessor


def sample(times, **columns):
    """Resample observations at the given January 2025 times."""
    data = pd.DataFrame(columns, index=pd.to_datetime(times))
    return MadisProcessor.set_regular_timestep(data, 2025)


def test_snap_per_variable_and_original_anchors():
    """Snap independently without shifting interpolation anchors."""
    out = sample(
        ['2025-01-01 00:45', '2025-01-01 01:10', '2025-01-01 02:15'],
        temperature=[0., np.nan, 90.], windSpeed=[1., 5., 9.],
    )
    assert out.loc['2025-01-01 01:00', 'temperature'] == 0
    assert out.loc['2025-01-01 01:00', 'windSpeed'] == 5
    assert out.loc['2025-01-01 02:00', 'temperature'] == 90
    assert out.index.equals(pd.date_range('2025-01-01', '2026-01-01',
                                          freq='h', inclusive='left'))
    out = sample(['2025-01-01 00:10', '2025-01-01 02:10'], value=[0., 120.])
    assert out.loc['2025-01-01 01:00', 'value'] == pytest.approx(50)


@pytest.mark.parametrize('angles', [[350., 10.], [10., 350.], [0., 360.]])
def test_circular_direction(angles):
    """Interpolate seam-crossing angles through north."""
    out = sample(['2025-01-01 00:00', '2025-01-01 02:00'], windDir=angles)
    assert out.loc['2025-01-01 01:00', 'windDir'] == pytest.approx(0)


def test_gap_limit_and_no_extrapolation():
    """Fill bounded gaps only, without extrapolating."""
    out = sample(
        ['2025-01-01 01:00', '2025-01-01 04:00', '2025-01-01 08:00'],
        value=[1., 4., 8.],
    )
    assert out.loc['2025-01-01 02:00', 'value'] == 2
    assert np.isnan(out.loc['2025-01-01 06:00', 'value'])
    assert np.isnan(out.loc['2025-01-01 00:00', 'value'])
    assert np.isnan(out.loc['2025-01-01 09:00', 'value'])


def test_snap_tolerance_ties_and_missing_columns():
    """Prefer later ties and never interpolate categorical flags."""
    out = sample(
        ['2025-01-01 00:45', '2025-01-01 01:15', '2025-01-01 02:16'],
        value=[1., 2., 3.], missing=[np.nan] * 3,
        windDirDD=['V', 'S', 'V'],
    )
    assert out.loc['2025-01-01 01:00', 'value'] == 2
    assert out.loc['2025-01-01 02:00', 'value'] != 3
    assert out['missing'].isna().all()
    assert out.loc['2025-01-01 01:00', 'windDirDD'] == 'S'
    assert pd.isna(out.loc['2025-01-01 02:00', 'windDirDD'])


def test_qc_accepts_north():
    """Accept zero and 360 degrees, but reject invalid directions."""
    data = pd.DataFrame({'windDir': [0., 360., -1., 361.],
                         'windDirDD': ['V'] * 4})
    out = MadisProcessor.do_quality_control(data, min_level=1)
    assert out['windDir'].iloc[:2].tolist() == [0., 360.]
    assert out['windDir'].iloc[2:].isna().all()
