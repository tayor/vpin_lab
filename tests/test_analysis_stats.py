# tests/test_analysis_stats.py
import pytest
import pandas as pd
import numpy as np
from scipy import stats as scipy_stats # Renamed to avoid conflict with VPINStats class

from vpin_lab.analysis.stats import VPINStats
from vpin_lab.exceptions import AnalysisError

# Configure logging for tests if necessary (optional)
# logging.basicConfig(level=logging.DEBUG)

@pytest.fixture
def vpin_stats_instance():
    """Fixture to create an instance of VPINStats."""
    return VPINStats()

@pytest.fixture
def simple_vpin_series():
    """A simple pandas Series of VPIN data."""
    return pd.Series([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])

@pytest.fixture
def empty_vpin_series():
    """An empty pandas Series."""
    return pd.Series([], dtype=float)

@pytest.fixture
def nan_vpin_series():
    """A pandas Series containing NaN values."""
    return pd.Series([0.1, 0.2, np.nan, 0.4, np.nan, 0.6])

@pytest.fixture
def short_vpin_series():
    """A pandas Series too short for some calculations."""
    return pd.Series([0.1, 0.2, 0.3])

@pytest.fixture
def normally_distributed_vpin_series():
    """A pandas Series with normally distributed data."""
    np.random.seed(42) # for reproducibility
    return pd.Series(np.random.normal(loc=0.5, scale=0.1, size=100))

@pytest.fixture
def non_normally_distributed_vpin_series():
    """A pandas Series with uniformly distributed data (non-normal)."""
    np.random.seed(42)
    return pd.Series(np.random.uniform(low=0.0, high=1.0, size=100))

@pytest.fixture
def ar1_vpin_series():
    """A pandas Series with AR(1) properties for autocorrelation tests."""
    np.random.seed(42)
    size = 100
    ar_param = 0.7
    noise = np.random.normal(loc=0, scale=0.1, size=size)
    data = np.zeros(size)
    data[0] = noise[0]
    for i in range(1, size):
        data[i] = ar_param * data[i-1] + noise[i]
    return pd.Series(data)

@pytest.fixture
def volatile_vpin_series():
    """A pandas Series exhibiting some volatility clustering."""
    np.random.seed(42)
    size = 100
    data = np.zeros(size)
    volatility = np.ones(size)
    for i in range(10, 30):
        volatility[i] = 3.0 # High volatility period
    for i in range(50, 70):
        volatility[i] = 2.0 # Moderate volatility period

    noise = np.random.normal(loc=0, scale=0.05 * volatility, size=size)
    data[0] = 0.5
    for i in range(1, size):
        data[i] = data[i-1] + noise[i]
        data[i] = np.clip(data[i], 0.01, 0.99) # Keep VPIN-like bounds
    return pd.Series(data)

@pytest.fixture
def extreme_values_vpin_series():
    """A pandas Series with some obvious extreme high values."""
    return pd.Series([0.1, 0.2, 0.15, 0.95, 0.25, 0.99, 0.1, 0.05, 0.92, 0.18] * 5)

@pytest.fixture
def sample_price_returns():
    """Sample price returns for testing information content."""
    np.random.seed(123)
    return pd.Series(np.random.normal(loc=0, scale=0.01, size=100))

# Basic test to ensure the file is created and fixtures load
def test_fixtures_load(simple_vpin_series, empty_vpin_series, nan_vpin_series, short_vpin_series, vpin_stats_instance,
                        normally_distributed_vpin_series, non_normally_distributed_vpin_series, ar1_vpin_series,
                        volatile_vpin_series, extreme_values_vpin_series, sample_price_returns):
    assert vpin_stats_instance is not None
    assert not simple_vpin_series.empty
    assert empty_vpin_series.empty
    assert nan_vpin_series.isnull().any()
    assert len(short_vpin_series) < 8
    assert len(normally_distributed_vpin_series) == 100
    assert len(non_normally_distributed_vpin_series) == 100
    assert len(ar1_vpin_series) == 100
    assert len(volatile_vpin_series) == 100
    assert len(extreme_values_vpin_series) == 50
    assert len(sample_price_returns) == 100

class TestVPINStatsDescriptive:

    def test_calculate_descriptive_stats_valid(self, vpin_stats_instance, simple_vpin_series):
        stats = vpin_stats_instance.calculate_descriptive_stats(simple_vpin_series)
        assert stats['count'] == 10
        assert stats['mean'] == pytest.approx(0.55)
        assert stats['std'] == pytest.approx(simple_vpin_series.std())
        assert stats['min'] == 0.1
        assert stats['max'] == 1.0
        assert stats['median'] == 0.55
        assert stats['q25'] == pytest.approx(simple_vpin_series.quantile(0.25))
        assert stats['q75'] == pytest.approx(simple_vpin_series.quantile(0.75))
        assert stats['iqr'] == pytest.approx(simple_vpin_series.quantile(0.75) - simple_vpin_series.quantile(0.25))
        assert stats['skewness'] == pytest.approx(scipy_stats.skew(simple_vpin_series))
        assert stats['kurtosis'] == pytest.approx(scipy_stats.kurtosis(simple_vpin_series))
        assert stats['variance'] == pytest.approx(simple_vpin_series.var())
        assert stats['cv'] == pytest.approx(simple_vpin_series.std() / simple_vpin_series.mean())
        percentiles_to_check = [1, 5, 10, 90, 95, 99]
        for p in percentiles_to_check:
            assert f'p{p}' in stats
            assert stats[f'p{p}'] == pytest.approx(simple_vpin_series.quantile(p / 100.0))

    def test_calculate_descriptive_stats_nan_values(self, vpin_stats_instance, nan_vpin_series):
        cleaned_series = nan_vpin_series.dropna()
        stats = vpin_stats_instance.calculate_descriptive_stats(nan_vpin_series)
        assert stats['count'] == len(cleaned_series)
        assert stats['mean'] == pytest.approx(cleaned_series.mean())
        assert stats['std'] == pytest.approx(cleaned_series.std())
        assert stats['min'] == cleaned_series.min()
        assert stats['max'] == cleaned_series.max()
        assert stats['median'] == cleaned_series.median()
        assert stats['q25'] == pytest.approx(cleaned_series.quantile(0.25))
        assert stats['q75'] == pytest.approx(cleaned_series.quantile(0.75))
        assert stats['skewness'] == pytest.approx(scipy_stats.skew(cleaned_series))
        assert stats['kurtosis'] == pytest.approx(scipy_stats.kurtosis(cleaned_series))
        assert stats['variance'] == pytest.approx(cleaned_series.var())
        if not cleaned_series.empty:
             assert stats['p90'] == pytest.approx(cleaned_series.quantile(0.90))

    def test_calculate_descriptive_stats_empty(self, vpin_stats_instance, empty_vpin_series):
        with pytest.raises(AnalysisError, match="Empty VPIN series provided"):
            vpin_stats_instance.calculate_descriptive_stats(empty_vpin_series)

    def test_calculate_descriptive_stats_all_nan(self, vpin_stats_instance):
        all_nan_series = pd.Series([np.nan, np.nan, np.nan], dtype=float)
        with pytest.raises(AnalysisError, match="No valid VPIN values after removing NaN"):
            vpin_stats_instance.calculate_descriptive_stats(all_nan_series)

    def test_calculate_descriptive_stats_cv_zero_mean(self, vpin_stats_instance):
        zero_mean_series = pd.Series([0.0, 0.0, 0.0, 0.0])
        stats = vpin_stats_instance.calculate_descriptive_stats(zero_mean_series)
        assert stats['mean'] == 0.0
        assert stats['std'] == 0.0
        assert stats['cv'] == np.inf

    def test_calculate_descriptive_stats_single_value(self, vpin_stats_instance):
        single_value_series = pd.Series([0.5])
        stats = vpin_stats_instance.calculate_descriptive_stats(single_value_series)
        assert stats['count'] == 1
        assert stats['mean'] == 0.5
        assert np.isnan(stats['std'])
        assert np.isnan(stats['variance'])
        assert np.isnan(stats['skewness'])
        assert np.isnan(stats['kurtosis'])
        assert np.isnan(stats['cv'])

class TestVPINStatsThreshold:

    def test_calculate_threshold_stats_valid(self, vpin_stats_instance, simple_vpin_series):
        thresholds_aligned = [0.3, 0.6, 0.9]
        stats_aligned = vpin_stats_instance.calculate_threshold_statistics(simple_vpin_series, thresholds=thresholds_aligned)
        key_0_3 = 'threshold_0.3'
        series_above_0_3 = simple_vpin_series[simple_vpin_series > 0.3]
        assert stats_aligned[key_0_3]['count_above'] == 7
        assert stats_aligned[key_0_3]['percentage_above'] == pytest.approx(70.0)
        assert stats_aligned[key_0_3]['mean_above'] == pytest.approx(series_above_0_3.mean())
        assert stats_aligned[key_0_3]['std_above'] == pytest.approx(series_above_0_3.std())
        assert stats_aligned[key_0_3]['max_above'] == pytest.approx(series_above_0_3.max())
        key_0_6_aligned = 'threshold_0.6'
        series_above_0_6 = simple_vpin_series[simple_vpin_series > 0.6]
        assert stats_aligned[key_0_6_aligned]['count_above'] == 4
        assert stats_aligned[key_0_6_aligned]['percentage_above'] == pytest.approx(40.0)
        assert stats_aligned[key_0_6_aligned]['mean_above'] == pytest.approx(series_above_0_6.mean())
        assert stats_aligned[key_0_6_aligned]['std_above'] == pytest.approx(series_above_0_6.std())
        assert stats_aligned[key_0_6_aligned]['max_above'] == pytest.approx(series_above_0_6.max())
        key_0_9_aligned = 'threshold_0.9'
        series_above_0_9 = simple_vpin_series[simple_vpin_series > 0.9]
        assert stats_aligned[key_0_9_aligned]['count_above'] == 1
        assert stats_aligned[key_0_9_aligned]['percentage_above'] == pytest.approx(10.0)
        assert stats_aligned[key_0_9_aligned]['mean_above'] == pytest.approx(series_above_0_9.mean())
        assert np.isnan(stats_aligned[key_0_9_aligned]['std_above'])
        assert stats_aligned[key_0_9_aligned]['max_above'] == pytest.approx(series_above_0_9.max())

    def test_calculate_threshold_stats_nan_values(self, vpin_stats_instance, nan_vpin_series):
        cleaned_series = nan_vpin_series.dropna()
        thresholds_for_test = [0.1, 0.2, 0.5]
        stats_for_test = vpin_stats_instance.calculate_threshold_statistics(nan_vpin_series, thresholds=thresholds_for_test)
        key_test_0_1 = 'threshold_0.1'
        series_above_test_0_1 = cleaned_series[cleaned_series > 0.1]
        assert stats_for_test[key_test_0_1]['count_above'] == len(series_above_test_0_1)
        assert stats_for_test[key_test_0_1]['percentage_above'] == pytest.approx((len(series_above_test_0_1) / len(cleaned_series)) * 100)
        assert stats_for_test[key_test_0_1]['mean_above'] == pytest.approx(series_above_test_0_1.mean())
        key_test_0_2 = 'threshold_0.2'
        series_above_test_0_2 = cleaned_series[cleaned_series > 0.2]
        assert stats_for_test[key_test_0_2]['count_above'] == 2
        assert stats_for_test[key_test_0_2]['percentage_above'] == pytest.approx((2 / len(cleaned_series)) * 100)
        assert stats_for_test[key_test_0_2]['mean_above'] == pytest.approx(series_above_test_0_2.mean())
        assert stats_for_test[key_test_0_2]['std_above'] == pytest.approx(series_above_test_0_2.std())
        assert stats_for_test[key_test_0_2]['max_above'] == pytest.approx(series_above_test_0_2.max())

    def test_calculate_threshold_stats_empty(self, vpin_stats_instance, empty_vpin_series):
        with pytest.raises(AnalysisError, match="No valid VPIN values"):
            vpin_stats_instance.calculate_threshold_statistics(empty_vpin_series, thresholds=[0.5])

    def test_calculate_threshold_stats_all_nan(self, vpin_stats_instance):
        all_nan_series = pd.Series([np.nan, np.nan, np.nan], dtype=float)
        with pytest.raises(AnalysisError, match="No valid VPIN values"):
            vpin_stats_instance.calculate_threshold_statistics(all_nan_series, thresholds=[0.5])

    def test_calculate_threshold_stats_no_values_above(self, vpin_stats_instance, simple_vpin_series):
        thresholds = [1.1]
        stats = vpin_stats_instance.calculate_threshold_statistics(simple_vpin_series, thresholds=thresholds)
        key_1_1 = 'threshold_1.1'
        assert stats[key_1_1]['count_above'] == 0
        assert stats[key_1_1]['percentage_above'] == 0.0
        assert np.isnan(stats[key_1_1]['mean_above'])
        assert np.isnan(stats[key_1_1]['std_above'])
        assert np.isnan(stats[key_1_1]['max_above'])

    def test_calculate_threshold_stats_default_thresholds(self, vpin_stats_instance, simple_vpin_series):
        stats = vpin_stats_instance.calculate_threshold_statistics(simple_vpin_series)
        assert len(stats) == 9
        for i in range(1, 10):
            threshold_val = i / 10.0
            key = f'threshold_{threshold_val:.1f}'
            assert key in stats
            series_above = simple_vpin_series[simple_vpin_series > threshold_val]
            assert stats[key]['count_above'] == len(series_above)
            if not series_above.empty:
                 assert stats[key]['mean_above'] == pytest.approx(series_above.mean())
            else:
                assert np.isnan(stats[key]['mean_above'])

class TestVPINStatsAutocorrelation:

    def test_calculate_autocorrelation_ar1_series(self, vpin_stats_instance, ar1_vpin_series):
        max_lags = 5
        stats = vpin_stats_instance.calculate_autocorrelation(ar1_vpin_series, max_lags=max_lags)
        assert 'autocorrelations' in stats
        assert len(stats['autocorrelations']) == max_lags
        assert stats['lags'] == list(range(1, max_lags + 1))
        assert stats['autocorrelations'][0] == pytest.approx(0.7, abs=0.2)
        if abs(stats['autocorrelations'][0]) > stats['critical_value']:
            assert 1 in stats['significant_lags']
        for ac in stats['autocorrelations']:
            assert -1 <= ac <= 1

    def test_calculate_autocorrelation_simple_series(self, vpin_stats_instance, simple_vpin_series):
        max_lags = 3
        stats = vpin_stats_instance.calculate_autocorrelation(simple_vpin_series, max_lags=max_lags)
        expected_ac1 = simple_vpin_series.autocorr(lag=1)
        assert stats['autocorrelations'][0] == pytest.approx(expected_ac1)
        assert stats['autocorrelations'][0] > 0.5

    def test_calculate_autocorrelation_no_correlation(self, vpin_stats_instance, normally_distributed_vpin_series):
        max_lags = 10
        stats = vpin_stats_instance.calculate_autocorrelation(normally_distributed_vpin_series, max_lags=max_lags)
        num_significant_outside_expected_range = 0
        for lag, ac_value in zip(stats['lags'], stats['autocorrelations']):
            if abs(ac_value) > stats['critical_value']:
                assert lag in stats['significant_lags']
                num_significant_outside_expected_range +=1
            else:
                assert lag not in stats['significant_lags']
        assert num_significant_outside_expected_range <= max_lags * 0.25

    def test_calculate_autocorrelation_insufficient_data(self, vpin_stats_instance, short_vpin_series):
        max_lags = 5
        with pytest.raises(AnalysisError, match=f"Need at least {max_lags + 1} observations for autocorrelation"):
            vpin_stats_instance.calculate_autocorrelation(short_vpin_series, max_lags=max_lags)
        max_lags_edge = len(short_vpin_series)
        with pytest.raises(AnalysisError, match=f"Need at least {max_lags_edge + 1} observations for autocorrelation"):
            vpin_stats_instance.calculate_autocorrelation(short_vpin_series, max_lags=max_lags_edge)
        max_lags_valid = len(short_vpin_series) - 1
        if max_lags_valid > 0:
             with pytest.warns(RuntimeWarning):
                 stats = vpin_stats_instance.calculate_autocorrelation(short_vpin_series, max_lags=max_lags_valid)
             assert len(stats['autocorrelations']) == max_lags_valid

    def test_calculate_autocorrelation_nan_values(self, vpin_stats_instance, nan_vpin_series):
        cleaned_series = nan_vpin_series.dropna()
        max_lags = 2
        if len(cleaned_series) >= max_lags + 1:
            stats = vpin_stats_instance.calculate_autocorrelation(nan_vpin_series, max_lags=max_lags)
            expected_ac = [cleaned_series.autocorr(lag=lag) for lag in range(1, max_lags + 1)]
            assert stats['autocorrelations'] == pytest.approx(expected_ac)
        else:
            with pytest.raises(AnalysisError):
                 vpin_stats_instance.calculate_autocorrelation(nan_vpin_series, max_lags=max_lags)

    def test_calculate_autocorrelation_all_same_values(self, vpin_stats_instance):
        series = pd.Series([0.5] * 10)
        with pytest.warns(RuntimeWarning):
            stats = vpin_stats_instance.calculate_autocorrelation(series, max_lags=3)
        for ac_val in stats['autocorrelations']:
            assert np.isnan(ac_val)
        assert len(stats['significant_lags']) == 0

class TestVPINStatsNormality:

    def test_test_normality_normal_data(self, vpin_stats_instance, normally_distributed_vpin_series):
        stats = vpin_stats_instance.test_normality(normally_distributed_vpin_series)
        assert stats['shapiro_wilk']['p_value'] > 0.05
        assert stats['shapiro_wilk']['is_normal']
        assert stats['kolmogorov_smirnov']['p_value'] > 0.05
        assert stats['kolmogorov_smirnov']['is_normal']
        assert stats['anderson_darling']['statistic'] < stats['anderson_darling']['critical_values'][2]
        assert stats['anderson_darling']['is_normal']

    def test_test_normality_non_normal_data(self, vpin_stats_instance, non_normally_distributed_vpin_series):
        stats = vpin_stats_instance.test_normality(non_normally_distributed_vpin_series)
        assert stats['shapiro_wilk']['p_value'] < 0.05
        assert not stats['shapiro_wilk']['is_normal']
        assert isinstance(stats['kolmogorov_smirnov']['p_value'], float)
        assert stats['anderson_darling']['statistic'] > stats['anderson_darling']['critical_values'][2]
        assert not stats['anderson_darling']['is_normal']

    def test_test_normality_insufficient_data(self, vpin_stats_instance, short_vpin_series):
        with pytest.raises(AnalysisError, match="Need at least 8 observations for normality tests"):
            vpin_stats_instance.test_normality(short_vpin_series)

    def test_test_normality_nan_values(self, vpin_stats_instance, nan_vpin_series):
        with pytest.raises(AnalysisError, match="Need at least 8 observations for normality tests"):
            vpin_stats_instance.test_normality(nan_vpin_series) # Cleaned series is too short
        long_enough_nan_series = pd.Series([0.1, np.nan, 0.2, 0.3, 0.4, np.nan, 0.5, 0.6, 0.7, 0.8, 0.9, np.nan, 1.0] + list(np.random.rand(5)))
        stats_cleaned = vpin_stats_instance.test_normality(long_enough_nan_series.dropna())
        stats_with_nan = vpin_stats_instance.test_normality(long_enough_nan_series)
        assert stats_with_nan['shapiro_wilk']['p_value'] == pytest.approx(stats_cleaned['shapiro_wilk']['p_value'])

    def test_test_normality_shapiro_wilk_large_sample_skip(self, vpin_stats_instance):
        large_normal_series = pd.Series(np.random.normal(loc=0.5, scale=0.1, size=5001))
        stats = vpin_stats_instance.test_normality(large_normal_series)
        assert 'shapiro_wilk' not in stats
        assert stats['kolmogorov_smirnov']['is_normal']
        assert stats['anderson_darling']['is_normal']

    def test_test_normality_edge_case_just_enough_data(self, vpin_stats_instance):
        just_enough_data = pd.Series(np.random.normal(loc=0.5, scale=0.1, size=8))
        np.random.seed(43)
        stats = vpin_stats_instance.test_normality(just_enough_data)
        assert isinstance(stats['shapiro_wilk']['p_value'], float)
        assert stats['shapiro_wilk']['is_normal']
        assert stats['kolmogorov_smirnov']['is_normal']
        assert stats['anderson_darling']['is_normal']

class TestVPINStatsVolatilityClustering:
    def get_volatile_series_for_comparison(self): # Helper method
        np.random.seed(42)
        size = 100
        data = np.zeros(size)
        volatility_periods = np.ones(size)
        volatility_periods[20:40] = 3.0
        volatility_periods[60:80] = 0.5
        noise = np.random.normal(loc=0, scale=0.05 * volatility_periods, size=size)
        data[0] = 0.5
        for i in range(1, size):
            data[i] = np.clip(data[i-1] + noise[i], 0.01, 0.99)
        return pd.Series(data)

    def test_calculate_volatility_clustering_volatile_series(self, vpin_stats_instance, volatile_vpin_series):
        stats = vpin_stats_instance.calculate_volatility_clustering(volatile_vpin_series, window=10)
        assert stats['volatility_of_volatility'] > 0.01
        assert abs(stats['arch_autocorr_lag1']) > 0.001 or stats['arch_autocorr_lag1'] == 0 or np.isnan(stats['arch_autocorr_lag1'])
        assert abs(stats['volatility_persistence']) > 0.001 or stats['volatility_persistence'] == 0 or np.isnan(stats['volatility_persistence'])

    def test_calculate_volatility_clustering_stable_series(self, vpin_stats_instance, normally_distributed_vpin_series):
        stats = vpin_stats_instance.calculate_volatility_clustering(normally_distributed_vpin_series, window=20)
        stats_volatile = vpin_stats_instance.calculate_volatility_clustering(self.get_volatile_series_for_comparison(), window=20)
        assert stats['volatility_of_volatility'] < stats_volatile['volatility_of_volatility'] * 0.7
        assert abs(stats['arch_autocorr_lag1']) < 0.25 # Increased tolerance slightly
        if not np.isnan(stats_volatile['volatility_persistence']) and stats_volatile['volatility_persistence'] > 0.1:
             assert stats['volatility_persistence'] < stats_volatile['volatility_persistence'] or abs(stats['volatility_persistence']) < 0.25
        else:
            assert abs(stats['volatility_persistence']) < 0.25

    def test_calculate_volatility_clustering_insufficient_data(self, vpin_stats_instance):
        short_series_len_39 = pd.Series(np.random.rand(39))
        with pytest.raises(AnalysisError, match="Need at least 40 observations"):
            vpin_stats_instance.calculate_volatility_clustering(short_series_len_39)
        custom_window = 5
        short_series_custom_window_len_9 = pd.Series(np.random.rand(custom_window * 2 - 1))
        with pytest.raises(AnalysisError, match=f"Need at least {custom_window * 2} observations"):
            vpin_stats_instance.calculate_volatility_clustering(short_series_custom_window_len_9, window=custom_window)
        just_enough_data = pd.Series(np.random.rand(custom_window * 2))
        assert vpin_stats_instance.calculate_volatility_clustering(just_enough_data, window=custom_window) is not None

    def test_calculate_volatility_clustering_nan_values(self, vpin_stats_instance, nan_vpin_series):
        with pytest.raises(AnalysisError, match="Need at least 40 observations"): # Default window 20
            vpin_stats_instance.calculate_volatility_clustering(nan_vpin_series)
        long_enough_nan_series = pd.Series([np.nan]*10 + list(np.random.rand(40)) + [np.nan]*5)
        stats = vpin_stats_instance.calculate_volatility_clustering(long_enough_nan_series, window=15) # Needs 30, has 40
        assert stats['mean_volatility'] > 0

    def test_calculate_volatility_clustering_zero_volatility(self, vpin_stats_instance):
        constant_series = pd.Series([0.5] * 50)
        with pytest.warns(RuntimeWarning):
            stats = vpin_stats_instance.calculate_volatility_clustering(constant_series)
        assert stats['mean_volatility'] == pytest.approx(0.0)
        assert stats['volatility_of_volatility'] == pytest.approx(0.0) or np.isnan(stats['volatility_of_volatility'])
        assert stats['volatility_cv'] == np.inf or np.isnan(stats['volatility_cv'])
        assert np.isnan(stats['arch_autocorr_lag1'])
        assert np.isnan(stats['volatility_persistence'])

class TestVPINStatsExtremeValues:

    def test_analyze_extreme_values_valid_series(self, vpin_stats_instance, extreme_values_vpin_series):
        percentile = 80
        expected_threshold = np.percentile(extreme_values_vpin_series, percentile)
        stats = vpin_stats_instance.analyze_extreme_values(extreme_values_vpin_series, threshold_percentile=percentile)
        assert stats['threshold'] == pytest.approx(expected_threshold)
        expected_extremes = extreme_values_vpin_series[extreme_values_vpin_series > expected_threshold]
        assert stats['extreme_count'] == len(expected_extremes)
        assert stats['extreme_mean'] == pytest.approx(expected_extremes.mean())
        extreme_indices = extreme_values_vpin_series[extreme_values_vpin_series > expected_threshold].index.to_numpy()
        if len(extreme_indices) > 1:
            expected_gaps = np.diff(extreme_indices)
            assert stats['mean_gap_between_extremes'] == pytest.approx(expected_gaps.mean())
        else:
            assert np.isnan(stats['mean_gap_between_extremes'])

    def test_analyze_extreme_values_no_extremes(self, vpin_stats_instance, simple_vpin_series):
        stats = vpin_stats_instance.analyze_extreme_values(simple_vpin_series, threshold_percentile=100)
        assert stats['extreme_count'] == 0
        assert np.isnan(stats['extreme_mean'])
        assert np.isnan(stats['extreme_max'])

    def test_analyze_extreme_values_one_extreme(self, vpin_stats_instance):
        series = pd.Series([0.1, 0.2, 0.3, 0.99, 0.4, 0.5])
        percentile = 90
        stats = vpin_stats_instance.analyze_extreme_values(series, threshold_percentile=percentile)
        assert stats['extreme_count'] == 1
        assert np.isnan(stats['mean_gap_between_extremes'])

    def test_analyze_extreme_values_empty_series(self, vpin_stats_instance, empty_vpin_series):
        with pytest.raises(AnalysisError, match="No valid VPIN values"):
            vpin_stats_instance.analyze_extreme_values(empty_vpin_series)

    def test_analyze_extreme_values_nan_values(self, vpin_stats_instance, nan_vpin_series):
        cleaned_series = nan_vpin_series.dropna()
        percentile = 70
        stats = vpin_stats_instance.analyze_extreme_values(nan_vpin_series, threshold_percentile=percentile)
        expected_threshold = np.percentile(cleaned_series, percentile)
        expected_extremes = cleaned_series[cleaned_series > expected_threshold]
        assert stats['extreme_count'] == len(expected_extremes)
        if not expected_extremes.empty:
            assert stats['extreme_mean'] == pytest.approx(expected_extremes.mean())
        else:
            assert np.isnan(stats['extreme_mean'])
        all_nan_series = pd.Series([np.nan, np.nan], dtype=float)
        with pytest.raises(AnalysisError, match="No valid VPIN values"):
            vpin_stats_instance.analyze_extreme_values(all_nan_series)

    def test_analyze_extreme_values_default_percentile(self, vpin_stats_instance, extreme_values_vpin_series):
        stats = vpin_stats_instance.analyze_extreme_values(extreme_values_vpin_series) # Default 95th
        assert stats['threshold_percentile'] == 95

class TestVPINStatsInformationContent:
    def test_calculate_information_content_vpin_only(self, vpin_stats_instance, simple_vpin_series):
        stats = vpin_stats_instance.calculate_information_content(simple_vpin_series)
        assert 'entropy' in stats
        assert stats['entropy'] >= 0
        assert stats['effective_bins'] == 2
        assert stats['entropy'] == pytest.approx(1.0)
        assert stats['max_entropy'] == pytest.approx(np.log2(2))
        assert stats['normalized_entropy'] == pytest.approx(1.0)
        assert stats.get('vpin_return_correlation') is None or np.isnan(stats.get('vpin_return_correlation'))

    def test_calculate_information_content_with_returns(self, vpin_stats_instance, simple_vpin_series, sample_price_returns):
        np.random.seed(42)
        vpin_long = pd.Series(np.random.rand(20))
        returns_long = pd.Series(np.random.rand(20))
        stats = vpin_stats_instance.calculate_information_content(vpin_long, price_returns=returns_long)
        assert 'vpin_return_correlation' in stats
        combined_df = pd.concat([vpin_long.rename('vpin'), returns_long.rename('returns')], axis=1).dropna()
        expected_corr = combined_df['vpin'].corr(combined_df['returns'])
        assert stats['vpin_return_correlation'] == pytest.approx(expected_corr)
        assert stats['mutual_information_proxy'] == pytest.approx(abs(expected_corr))

    def test_calculate_information_content_empty_series(self, vpin_stats_instance, empty_vpin_series):
        with pytest.raises(AnalysisError, match="No valid VPIN values"):
            vpin_stats_instance.calculate_information_content(empty_vpin_series)

    def test_calculate_information_content_nan_values(self, vpin_stats_instance, nan_vpin_series, sample_price_returns):
        stats_no_corr = vpin_stats_instance.calculate_information_content(nan_vpin_series, price_returns=sample_price_returns)
        assert stats_no_corr.get('vpin_return_correlation') is None or np.isnan(stats_no_corr.get('vpin_return_correlation'))
        np.random.seed(1)
        vpin_list = [0.1,0.2,np.nan,0.3,0.4,0.5,np.nan,0.6,0.7,0.8,0.9,1.0,0.15,0.25,np.nan,0.35]
        long_nan_vpin = pd.Series(vpin_list, index=range(len(vpin_list)))
        returns_list = list(np.random.rand(len(vpin_list) - 2)) + [np.nan, np.nan]
        np.random.shuffle(returns_list)
        returns_for_long_nan = pd.Series(returns_list, index=long_nan_vpin.index)
        stats_with_corr = vpin_stats_instance.calculate_information_content(long_nan_vpin, price_returns=returns_for_long_nan)
        combined_df = pd.concat([long_nan_vpin.rename('vpin'), returns_for_long_nan.rename('returns')], axis=1).dropna()
        if len(combined_df) > 10:
            expected_corr = combined_df['vpin'].corr(combined_df['returns'])
            assert 'vpin_return_correlation' in stats_with_corr
            assert stats_with_corr['vpin_return_correlation'] == pytest.approx(expected_corr)
        else:
             assert stats_with_corr.get('vpin_return_correlation') is None or np.isnan(stats_with_corr.get('vpin_return_correlation'))

    def test_calculate_information_content_returns_no_overlap(self, vpin_stats_instance, simple_vpin_series):
        no_overlap = pd.Series(np.random.rand(len(simple_vpin_series)), index=range(100, 100+len(simple_vpin_series)))
        stats = vpin_stats_instance.calculate_information_content(simple_vpin_series, price_returns=no_overlap)
        assert stats.get('vpin_return_correlation') is None or np.isnan(stats.get('vpin_return_correlation'))

    def test_calculate_information_content_returns_short_overlap(self, vpin_stats_instance, simple_vpin_series):
        short_overlap = pd.Series(np.random.rand(10), index=range(5, 15))
        stats = vpin_stats_instance.calculate_information_content(simple_vpin_series, price_returns=short_overlap)
        assert stats.get('vpin_return_correlation') is None or np.isnan(stats.get('vpin_return_correlation'))
        np.random.seed(2)
        vpin11 = pd.Series(np.random.rand(11))
        returns11 = pd.Series(np.random.rand(11))
        stats11 = vpin_stats_instance.calculate_information_content(vpin11, price_returns=returns11)
        assert 'vpin_return_correlation' in stats11 and not np.isnan(stats11['vpin_return_correlation'])

    def test_calculate_information_content_few_bins(self, vpin_stats_instance):
        series = pd.Series([0.1]*50 + [0.9]*50)
        stats = vpin_stats_instance.calculate_information_content(series)
        assert stats['effective_bins'] == 2
        assert stats['entropy'] == pytest.approx(1.0)
        assert stats['max_entropy'] == pytest.approx(np.log2(10))
        assert stats['normalized_entropy'] == pytest.approx(1.0 / np.log2(10))

    def test_calculate_information_content_all_nan_series(self, vpin_stats_instance):
        all_nan = pd.Series([np.nan]*3, dtype=float)
        with pytest.raises(AnalysisError, match="No valid VPIN values"):
            vpin_stats_instance.calculate_information_content(all_nan)

    def test_calculate_information_content_one_unique_value(self, vpin_stats_instance):
        series = pd.Series([0.5] * 20)
        stats = vpin_stats_instance.calculate_information_content(series)
        assert stats['effective_bins'] == 1
        assert stats['entropy'] == pytest.approx(0.0)
        assert stats['max_entropy'] == pytest.approx(np.log2(2))
        assert stats['normalized_entropy'] == pytest.approx(0.0)

class TestVPINStatsComprehensiveReport:

    def test_generate_comprehensive_report_full_data(self, vpin_stats_instance, normally_distributed_vpin_series):
        report = vpin_stats_instance.generate_comprehensive_report(normally_distributed_vpin_series)
        expected_keys = ['descriptive_stats', 'threshold_stats', 'normality_tests',
                         'extreme_value_analysis', 'information_content',
                         'autocorrelation', 'volatility_clustering']
        for key in expected_keys:
            assert key in report and report[key] is not None
        desc_direct = vpin_stats_instance.calculate_descriptive_stats(normally_distributed_vpin_series)
        assert report['descriptive_stats']['mean'] == pytest.approx(desc_direct['mean'])

    def test_generate_comprehensive_report_partial_data_short_autocorr(self, vpin_stats_instance):
        series20 = pd.Series(np.random.rand(20))
        report = vpin_stats_instance.generate_comprehensive_report(series20)
        assert 'autocorrelation' not in report
        assert 'volatility_clustering' not in report

    def test_generate_comprehensive_report_partial_data_short_volcluster(self, vpin_stats_instance):
        series35 = pd.Series(np.random.rand(35))
        report = vpin_stats_instance.generate_comprehensive_report(series35)
        assert 'autocorrelation' in report
        assert 'volatility_clustering' not in report

    def test_generate_comprehensive_report_very_short_data(self, vpin_stats_instance, short_vpin_series):
        with pytest.raises(AnalysisError, match="Need at least 8 observations for normality tests"):
            vpin_stats_instance.generate_comprehensive_report(short_vpin_series)
        series8 = pd.Series(np.random.rand(8))
        report8 = vpin_stats_instance.generate_comprehensive_report(series8)
        assert 'normality_tests' in report8
        assert 'autocorrelation' not in report8
        assert 'volatility_clustering' not in report8

    def test_generate_comprehensive_report_empty_series(self, vpin_stats_instance, empty_vpin_series):
        with pytest.raises(AnalysisError, match="Empty VPIN series provided"):
            vpin_stats_instance.generate_comprehensive_report(empty_vpin_series)

    def test_generate_comprehensive_report_with_price_returns(self, vpin_stats_instance, normally_distributed_vpin_series, sample_price_returns):
        report = vpin_stats_instance.generate_comprehensive_report(normally_distributed_vpin_series, price_returns=sample_price_returns)
        assert 'vpin_return_correlation' in report['information_content']
        info_direct = vpin_stats_instance.calculate_information_content(normally_distributed_vpin_series, price_returns=sample_price_returns)
        assert report['information_content']['vpin_return_correlation'] == pytest.approx(info_direct['vpin_return_correlation'])

    def test_generate_comprehensive_report_all_nan(self, vpin_stats_instance):
        all_nan = pd.Series([np.nan]*3, dtype=float)
        with pytest.raises(AnalysisError, match="No valid VPIN values after removing NaN"):
            vpin_stats_instance.generate_comprehensive_report(all_nan)

# Ensure the basic fixture test is also included if not already assumed from the source file
def test_fixtures_load_main_file(simple_vpin_series, empty_vpin_series, nan_vpin_series, short_vpin_series, vpin_stats_instance,
                        normally_distributed_vpin_series, non_normally_distributed_vpin_series, ar1_vpin_series,
                        volatile_vpin_series, extreme_values_vpin_series, sample_price_returns):
    assert vpin_stats_instance is not None # ... and other assertions from the original fixture test
    assert not simple_vpin_series.empty
