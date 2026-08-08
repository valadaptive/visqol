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

namespace Visqol {

GammatoneFilterBank::GammatoneFilterBank(const size_t num_bands,
                                         const double min_freq)
    : num_bands_(num_bands),
      min_freq_(min_freq),
      groups_((num_bands + kBandGroupLanes - 1) / kBandGroupLanes) {}

size_t GammatoneFilterBank::GetNumBands() const { return num_bands_; }

double GammatoneFilterBank::GetMinFreq() const { return min_freq_; }

void GammatoneFilterBank::SetFilterCoefficients(
    const AMatrix<double>& filter_coeffs) {
  // One row per band: [A0, A11, A12, A13, A14, A2, B0, B1, B2, gain].
  for (auto& group : groups_) {
    group = BandGroup{};
  }
  for (size_t band = 0; band < num_bands_; ++band) {
    const double a0 = filter_coeffs(band, 0);
    const double gain = filter_coeffs(band, 9);
    BandGroup& group = groups_[band / kBandGroupLanes];
    const size_t lane = band % kBandGroupLanes;
    for (size_t stage = 0; stage < kNumStages; ++stage) {
      // The gain divides the first section's numerator, which cancels in the
      // normalized tap ratio.
      group.q[stage][lane] = filter_coeffs(band, 1 + stage) / a0;
    }
    group.neg_d1[lane] = -filter_coeffs(band, 7);
    group.neg_d2[lane] = -filter_coeffs(band, 8);
    const double output_scale = (a0 / gain) * a0 * a0 * a0;
    group.output_scale_sq[lane] = output_scale * output_scale;
  }
}

void GammatoneFilterBank::FilterGroupSumSquares(const BandGroup& group,
                                                const double* frame,
                                                size_t frame_size,
                                                double* out_sums) {
  double z0[kNumStages][kBandGroupLanes] = {};
  double z1[kNumStages][kBandGroupLanes] = {};
  double acc[kBandGroupLanes] = {};
  // Copy the coefficients to locals so the compiler can discount aliasing
  // with the state arrays when vectorizing the lane loops.
  double q[kNumStages][kBandGroupLanes];
  double neg_d1[kBandGroupLanes];
  double neg_d2[kBandGroupLanes];
  for (size_t stage = 0; stage < kNumStages; ++stage) {
    for (size_t lane = 0; lane < kBandGroupLanes; ++lane) {
      q[stage][lane] = group.q[stage][lane];
    }
  }
  for (size_t lane = 0; lane < kBandGroupLanes; ++lane) {
    neg_d1[lane] = group.neg_d1[lane];
    neg_d2[lane] = group.neg_d2[lane];
  }

  for (size_t i = 0; i < frame_size; ++i) {
    double sig[kBandGroupLanes];
    for (size_t lane = 0; lane < kBandGroupLanes; ++lane) {
      sig[lane] = frame[i];
    }
    for (size_t stage = 0; stage < kNumStages; ++stage) {
      for (size_t lane = 0; lane < kBandGroupLanes; ++lane) {
        const double y = sig[lane] + z0[stage][lane];
        z0[stage][lane] =
            q[stage][lane] * sig[lane] + z1[stage][lane] + neg_d1[lane] * y;
        z1[stage][lane] = neg_d2[lane] * y;
        sig[lane] = y;
      }
    }
    for (size_t lane = 0; lane < kBandGroupLanes; ++lane) {
      acc[lane] += sig[lane] * sig[lane];
    }
  }
  for (size_t lane = 0; lane < kBandGroupLanes; ++lane) {
    out_sums[lane] = acc[lane];
  }
}

void GammatoneFilterBank::ComputeBandRms(const std::vector<double>& frame,
                                         double* out) const {
  const double mean_scale = 1.0 / static_cast<double>(frame.size());
  for (size_t grp = 0; grp < groups_.size(); ++grp) {
    double sums[kBandGroupLanes];
    FilterGroupSumSquares(groups_[grp], frame.data(), frame.size(), sums);
    for (size_t lane = 0; lane < kBandGroupLanes; ++lane) {
      const size_t band = grp * kBandGroupLanes + lane;
      if (band < num_bands_) {
        out[band] =
            std::sqrt(sums[lane] * groups_[grp].output_scale_sq[lane] *
                      mean_scale);
      }
    }
  }
}
}  // namespace Visqol
