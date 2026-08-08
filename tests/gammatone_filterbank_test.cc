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

#include "gammatone_filterbank.h"

#include <cmath>
#include <vector>

#include "amatrix.h"
#include "equivalent_rectangular_bandwidth.h"
#include "gtest/gtest.h"

namespace Visqol {
namespace {

const size_t kSampleRate = 48000;
const double kMinFreq = 50;
const size_t kFrameSize = 3840;

// A deterministic pseudo-random, Hann-windowed frame (splitmix64 noise).
std::vector<double> MakeTestFrame() {
  uint64_t state = 0x2545F4914F6CDD1DULL;
  std::vector<double> frame(kFrameSize);
  for (size_t i = 0; i < kFrameSize; ++i) {
    state = state * 6364136223846793005ULL + 1442695040888963407ULL;
    const double noise =
        static_cast<double>(state >> 11) / static_cast<double>(1ULL << 53) -
        0.5;
    const double hann =
        0.5 - 0.5 * std::cos(2.0 * M_PI * i / (kFrameSize - 1.0));
    frame[i] = noise * hann;
  }
  return frame;
}

// Straightforward, unnormalized four-stage cascade used to check the
// algebraic reformulation in the optimized kernel. `coeffs` is one ERB
// coefficient row: [A0, A11, A12, A13, A14, A2, B0, B1, B2, gain].
double ScalarReferenceRms(const AMatrix<double>& filter_coeffs, size_t band,
                          const std::vector<double>& frame) {
  const double a0 = filter_coeffs(band, 0);
  const double a2 = filter_coeffs(band, 5);
  const double b1 = filter_coeffs(band, 7);
  const double b2 = filter_coeffs(band, 8);
  const double gain = filter_coeffs(band, 9);

  std::vector<double> signal = frame;
  for (size_t stage = 0; stage < 4; ++stage) {
    const double tap1 = filter_coeffs(band, 1 + stage);
    const double n0 = stage == 0 ? a0 / gain : a0;
    const double n1 = stage == 0 ? tap1 / gain : tap1;
    const double n2 = stage == 0 ? a2 / gain : a2;
    double z0 = 0.0;
    double z1 = 0.0;
    for (double& x : signal) {
      const double y = n0 * x + z0;
      z0 = n1 * x + z1 - b1 * y;
      z1 = n2 * x - b2 * y;
      x = y;
    }
  }
  double sum_sq = 0.0;
  for (const double y : signal) {
    sum_sq += y * y;
  }
  return std::sqrt(sum_sq / signal.size());
}

// The factored kernel must agree with a direct evaluation of the original
// cascaded filter to within floating-point reformulation error.
TEST(ComputeBandRmsTest, matches_scalar_sos_cascade) {
  for (const size_t num_bands : {21, 32}) {
    auto filter_bank = GammatoneFilterBank{num_bands, kMinFreq};
    auto erb = EquivalentRectangularBandwidth::MakeFilters(
        kSampleRate, num_bands, kMinFreq, kSampleRate / 2);
    AMatrix<double> filter_coeffs =
        AMatrix<double>(erb.filterCoeffs).FlipUpDown();
    filter_bank.SetFilterCoefficients(filter_coeffs);

    const std::vector<double> frame = MakeTestFrame();
    std::vector<double> actual(num_bands);
    filter_bank.ComputeBandRms(frame, actual.data());

    for (size_t band = 0; band < num_bands; ++band) {
      const double expected = ScalarReferenceRms(filter_coeffs, band, frame);
      const double relative_error =
          std::abs((actual[band] - expected) / expected);
      ASSERT_LT(relative_error, 1e-10)
          << num_bands << " bands, band " << band << ": " << actual[band]
          << " != " << expected;
    }
  }
}

}  // namespace
}  // namespace Visqol
