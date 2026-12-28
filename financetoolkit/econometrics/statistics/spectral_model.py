"""Spectral Analysis Model"""

__docformat__ = "google"

import numpy as np
import pandas as pd

from financetoolkit.utilities.error_model import InvalidArgumentError, check_option

SPECTRAL_METHODS = ["periodogram", "welch"]

# Welch (1967) averages the periodograms of segments of 256 values that overlap by half.
WELCH_SEGMENT_LENGTH = 256


def get_periodogram(
    series: pd.Series | np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Calculate the periodogram of a series: the squared size of its Fourier transform at the
    Fourier frequencies, an estimate of the spectral density.

    The formula is as follows:

    - X_k = sum(t=0..n-1, (x_t - bar(x)) * exp(-2 * pi * i * k * t / n))
    - f_k = k / n
    - P(f_k) = 2 * abs(X_k)^2 / n

    for $$k = 0$$, ..., $$floor(n / 2)$$, with i the imaginary unit. The density is one-sided: the
    frequency 0 and, for an even n, 0.5 are not doubled.

    So the density integrates to the variance (with n in the denominator) over the frequencies
    0 to 0.5 cycles per period. P(f) / (4π) is the periodogram per radian I(λ) = |Xₖ|² / (2πn) at
    λ = 2πf that the long memory estimators use, at every frequency but 0 and, for an even n, 0.5, where
    it is P(f) / (2π).

    - Schuster, A. (1898). "On the investigation of hidden periodicities with application to
      a supposed 26 day period of meteorological phenomena." Terrestrial Magnetism, 3(1), 13-41.

    Referenced against:
    - scipy, signal.periodogram: https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.periodogram.html

    Args:
        series (pd.Series | np.ndarray): The values, in time order, without missing values.

    Returns:
        tuple[np.ndarray, np.ndarray]: The frequencies (cycles per period) and the density.
    """
    values = np.asarray(series, dtype=float)
    count = len(values)
    transform = np.fft.rfft(values - values.mean())
    density = np.abs(transform) ** 2 / count
    density[1 : count // 2 + (count % 2)] *= 2

    return np.arange(len(transform)) / count, density


def get_cross_spectrum(
    first: np.ndarray, second: np.ndarray, segment_length: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Calculate the Welch (1967) estimates of the spectral densities of two series and of their
    cross-spectrum: the average over segments of `segment_length` values that overlap by half,
    each with its mean removed and tapered by a Hann window.

    The formula is as follows:

    - w_t = 0.5 - 0.5 * cos(2 * pi * t / L)
    - U = sum(t=0..L-1, w_t^2)
    - X_s(f_k) = sum(t=0..L-1, w_t * (x_t - bar(x_s)) * exp(-2 * pi * i * k * t / L))
    - S_xy(f_k) = 2 / (S * U) * sum(s=1..S, Conj(X_s(f_k)) * Y_s(f_k))

    with the segments $$s = 1$$, ..., S starting every $$floor(L / 2)$$ values, L = `segment_length`,
    $$w_t$$ the periodic Hann window, i the imaginary unit, $$Y_s$$ the same as $$X_s$$ for the second
    series and Conj the complex conjugate. The cross-spectrum is one-sided (the frequency 0
    and, for an even L, 0.5 not doubled); $$S_xx$$ and $$S_yy$$ are the same with x and y alone.

    Referenced against:
    - scipy, signal.csd: https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.csd.html

    Args:
        first (np.ndarray): The first series, without missing values.
        second (np.ndarray): The second series on the same dates.
        segment_length (int): The number of values per segment.

    Returns:
        tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]: The frequencies, Sxx, Syy and the
        complex Sxy.
    """
    first = np.asarray(first, dtype=float)
    second = np.asarray(second, dtype=float)
    step = segment_length - segment_length // 2
    starts = np.arange(0, len(first) - segment_length + 1, step)
    window = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(segment_length) / segment_length)

    indices = starts[:, np.newaxis] + np.arange(segment_length)
    first_segments = first[indices]
    second_segments = second[indices]
    first_transform = np.fft.rfft(
        window * (first_segments - first_segments.mean(axis=1, keepdims=True)), axis=1
    )
    second_transform = np.fft.rfft(
        window * (second_segments - second_segments.mean(axis=1, keepdims=True)),
        axis=1,
    )

    scale = np.full(first_transform.shape[1], 2.0)
    scale[0] = 1.0
    if segment_length % 2 == 0:
        scale[-1] = 1.0
    scale /= np.sum(window**2)

    first_density = scale * np.mean(np.abs(first_transform) ** 2, axis=0)
    second_density = scale * np.mean(np.abs(second_transform) ** 2, axis=0)
    cross_density = scale * np.mean(np.conj(first_transform) * second_transform, axis=0)
    frequencies = np.arange(first_transform.shape[1]) / segment_length

    return frequencies, first_density, second_density, cross_density


def get_segment_length(count: int, segment_length: int | None) -> int:
    """
    The segment length of the Welch estimates: `segment_length`, or 256 values (all of them for
    a shorter series), at least 4 and at most the number of values.
    """
    length = (
        min(WELCH_SEGMENT_LENGTH, count) if segment_length is None else segment_length
    )
    if length < 4 or length > count:  # noqa: PLR2004
        raise InvalidArgumentError(
            f"segment_length must be between 4 and the {count} values of the series, not {length}."
        )

    return length


def get_spectral_density(
    series: pd.Series,
    method: str = "periodogram",
    segment_length: int | None = None,
) -> pd.Series:
    """
    Calculate the spectral density of a series: how much of its variance comes from cycles of
    each length, with peaks at the frequencies of its cycles (Priestley, 1981).

    The methods are as follows:

    - Periodogram: P(fₖ) = 2·|Σ(xₜ - x̄)·e^(-2πikt / n)|² / n at fₖ = k / n (see get_periodogram)
    - Welch (1967): the average of the periodograms of segments of L values that overlap by half,
      each tapered by a Hann window, which trades frequency resolution (1 / L) for a lower variance
      (see get_cross_spectrum)

    - Priestley, M.B. (1981). "Spectral Analysis and Time Series." Academic Press.
    - Welch, P.D. (1967). "The use of fast Fourier transform for the estimation of power spectra:
      A method based on time averaging over short, modified periodograms." IEEE Transactions on
      Audio and Electroacoustics, 15(2), 70-73.

    Args:
        series (pd.Series): The values, in time order.
        method (str, optional): The estimator. Options are: "periodogram" (periodogram), "welch"
            (Welch's averaged periodogram). Defaults to "periodogram".
        segment_length (int | None, optional): The values per segment of the Welch estimate.
            Defaults to None, which takes 256 (or every value of a shorter series).

    Returns:
        pd.Series: The density per frequency (cycles per period) from 0 to 0.5.
    """
    check_option("method", method, SPECTRAL_METHODS)
    values = series.dropna().to_numpy(dtype=float)
    if len(values) < 4:  # noqa: PLR2004
        raise ValueError(f"At least 4 values are needed, not {len(values)}.")

    if method == "periodogram":
        frequencies, density = get_periodogram(values)
    else:
        frequencies, density, _, _ = get_cross_spectrum(
            values, values, get_segment_length(len(values), segment_length)
        )

    return pd.Series(density, index=pd.Index(frequencies, name="Frequency"))


def get_coherence(
    first: pd.Series, second: pd.Series, segment_length: int | None = None
) -> pd.DataFrame:
    """
    Calculate the coherence and phase of two series: how strongly they move together at each
    frequency, a correlation per cycle length, and which one leads (Granger and Hatanaka, 1964).

    The formula is as follows:

    - Coherence(f) = abs(S_xy(f))^2 / (S_xx(f) * S_yy(f))
    - Phase(f) = Arg(S_xy(f))

    with the Welch estimates of the spectra over the dates both series have (see
    `get_cross_spectrum`). The coherence lies between 0 (unrelated at f) and 1. Arg is the
    angle of a complex number, so the phase is in radians between -pi and pi; a negative
    phase means the second series lags the first by -Phase(f) / ($$2 * pi * f$$) periods.

    - Granger, C.W.J. and Hatanaka, M. (1964). "Spectral Analysis of Economic Time Series."
      Princeton University Press.

    Referenced against:
    - scipy, signal.coherence: https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.coherence.html

    Args:
        first (pd.Series): The first series.
        second (pd.Series): The second series.
        segment_length (int | None, optional): The values per segment of the Welch estimates.
            Defaults to None, which takes 256 (or every value of a shorter sample).

    Returns:
        pd.DataFrame: The Coherence and Phase per frequency (cycles per period) from 0 to 0.5.
    """
    pair = pd.concat([first, second], axis=1).dropna()
    if len(pair) < 4:  # noqa: PLR2004
        raise ValueError(f"At least 4 shared dates are needed, not {len(pair)}.")

    length = get_segment_length(len(pair), segment_length)
    if segment_length is None and length == len(pair):
        # One segment always has a coherence of 1, so a short sample takes three segments that overlap by half.  # noqa: E501
        length = max(len(pair) // 2, 4)
    frequencies, first_density, second_density, cross_density = get_cross_spectrum(
        pair.iloc[:, 0].to_numpy(), pair.iloc[:, 1].to_numpy(), length
    )

    with np.errstate(divide="ignore", invalid="ignore"):
        coherence = np.abs(cross_density) ** 2 / (first_density * second_density)

    return pd.DataFrame(
        {"Coherence": coherence, "Phase": np.angle(cross_density)},
        index=pd.Index(frequencies, name="Frequency"),
    )
