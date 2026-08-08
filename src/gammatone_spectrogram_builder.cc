// Copyright 2019 Google LLC, Andrew Hines
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//      http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include "gammatone_spectrogram_builder.h"

#include <math.h>

#include <cmath>
#include <utility>
#include <vector>

#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "amatrix.h"
#include "analysis_window.h"
#include "audio_signal.h"
#include "equivalent_rectangular_bandwidth.h"
#include "spectrogram.h"

namespace Visqol {

const double GammatoneSpectrogramBuilder::kSpeechModeMaxFreq = 8000.0;

GammatoneSpectrogramBuilder::GammatoneSpectrogramBuilder(
    const GammatoneFilterBank& filter_bank, const bool use_speech_mode)
    : filter_bank_(filter_bank), speech_mode_(use_speech_mode) {}

absl::StatusOr<Spectrogram> GammatoneSpectrogramBuilder::Build(
    const AudioSignal& signal, const AnalysisWindow& window) {
  const AMatrix<double>& sig = signal.data_matrix;
  size_t sample_rate = signal.sample_rate;
  double max_freq = speech_mode_ ? kSpeechModeMaxFreq : sample_rate / 2.0;

  // Get gammatone coeffients.
  ErbFiltersResult erb_rslt = EquivalentRectangularBandwidth::MakeFilters(
      sample_rate, filter_bank_.GetNumBands(), filter_bank_.GetMinFreq(),
      max_freq);
  AMatrix<double> filter_coeffs = AMatrix<double>(erb_rslt.filterCoeffs);
  filter_coeffs = filter_coeffs.FlipUpDown();

  // Set the filter coefficients.
  filter_bank_.SetFilterCoefficients(filter_coeffs);

  // Set up the windowing.
  size_t hop_size = window.size * window.overlap;

  // Ensure that the signal is large enough.
  if (sig.NumRows() <= window.size) {
    return absl::InvalidArgumentError(
        absl::StrCat("Too few samples (", sig.NumRows(),
                     ") in signal to  build spectrogram (", window.size,
                     " required minimum)."));
  }
  size_t num_cols = 1 + floor((sig.NumRows() - window.size) / hop_size);
  AMatrix<double> out_matrix(filter_bank_.GetNumBands(), num_cols);

  // Precompute the Hann window once (applied to every frame).
  std::vector<double> hann(window.size);
  for (size_t i = 0; i < window.size; ++i) {
    hann[i] = 0.5 - (0.5 * cos(2.0 * M_PI * i / (window.size - 1)));
  }

  // The signal is mono, so its samples are contiguous in column 0.
  const double* samples = sig.MemPtr();
  std::vector<double> windowed_frame(window.size);
  std::vector<double> band_rms(filter_bank_.GetNumBands());
  for (size_t i = 0; i < num_cols; i++) {
    // Select the next frame from the input signal and apply the Hann window.
    const double* frame = samples + i * hop_size;
    for (size_t j = 0; j < window.size; ++j) {
      windowed_frame[j] = hann[j] * frame[j];
    }

    // Run the filter bank and set this frame as a column in the spectrogram.
    filter_bank_.ComputeBandRms(windowed_frame, band_rms.data());
    for (size_t band = 0; band < band_rms.size(); ++band) {
      out_matrix(band, i) = band_rms[band];
    }
  }

  // Order the center freq bands from lowest to highest.
  std::vector<double> ordered_cfb;
  ordered_cfb.reserve(erb_rslt.centerFreqs.size());
  for (auto itr = erb_rslt.centerFreqs.rbegin();
       itr != erb_rslt.centerFreqs.rend(); ++itr) {
    ordered_cfb.push_back(*itr);
  }

  Spectrogram spectro(std::move(out_matrix));
  spectro.SetCenterFreqBands(ordered_cfb);
  return spectro;
}
}  // namespace Visqol
