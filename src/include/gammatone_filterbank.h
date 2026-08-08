/*
 * Copyright 2019 Google LLC, Andrew Hines
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *      http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#ifndef VISQOL_INCLUDE_GAMMATONEFILTERBANK_H_
#define VISQOL_INCLUDE_GAMMATONEFILTERBANK_H_

#include <cstddef>
#include <vector>

#include "amatrix.h"

namespace Visqol {

/**
 * A bank of gammatone filters, one per frequency band of the spectrogram.
 *
 * The spectrogram only needs the RMS of each band's output over each frame,
 * so this class never materializes the filtered signals: ComputeBandRms()
 * accumulates the squared filter output in registers, which avoids the
 * per-stage, per-band heap buffers that a sample-by-sample filter API would
 * otherwise allocate for every frame.
 */
class GammatoneFilterBank {
 public:
  /**
   * Constructs the GammatoneFilterBank with the specified number of bands and
   * the minimum frequency to utilise.
   *
   * @param num_bands The number of frequency bands to filter with. There will
   *    be this number of bands in the spectrogram that is produced.
   * @param min_freq The lowest frequency value to include in the filter.
   */
  GammatoneFilterBank(const size_t num_bands, const double min_freq);

  /**
   * Get the number of bands in this filter bank.
   *
   * @return The number of bands in this filter bank.
   */
  size_t GetNumBands() const;

  /**
   * Get the lowest frequency that is used in this filter bank.
   *
   * @return The lowest frequency that is used in this filter bank.
   */
  double GetMinFreq() const;

  /**
   * Set the equivalent rectangular bandwidth filter coefficients that are to
   * be used.
   *
   * @param filter_coeffs One row per band, columns [A0, A11, A12, A13, A14,
   *    A2, B0, B1, B2, gain]. The third numerator tap A2 is always zero in
   *    the ERB design and is ignored.
   */
  void SetFilterCoefficients(const AMatrix<double>& filter_coeffs);

  /**
   * Runs `frame` through every band's four-stage biquad cascade with zero
   * initial state and writes each band's RMS over the frame to `out`.
   *
   * @param frame A windowed frame of input samples.
   * @param out Output array with room for at least GetNumBands() values.
   */
  void ComputeBandRms(const std::vector<double>& frame, double* out) const;

 private:
  static constexpr size_t kNumStages = 4;
  /**
   * The number of bands processed together as coefficient-major "lanes".
   * The cascade's per-sample recurrence is a serial dependency chain, so
   * running a group of independent bands per pass hides that latency (even
   * scalar), and stride-1 lane arrays let the compiler vectorize across
   * bands with whatever SIMD width the target offers.
   */
  static constexpr size_t kBandGroupLanes = 8;

  /**
   * Coefficients of the factored cascade for a group of bands, one band per
   * lane. Unused lanes in the final group are all-zero.
   *
   * Factoring each section's first numerator tap n0 out of
   * (n0 + n1*z^-1) / D as n0 * (1 + q*z^-1) / D lets the four constant n0
   * factors (and the gain division of the first section) be applied once to
   * the accumulated energy instead of to every sample: the per-sample update
   * is the normalized transposed direct-form II recurrence
   *    y  = x + z0
   *    z0 = q*x + z1 - d1*y
   *    z1 = -d2*y
   * and the band's output is scaled afterwards by output_scale. The
   * denominator negations are folded into the stored coefficients.
   */
  struct BandGroup {
    double q[kNumStages][kBandGroupLanes];
    double neg_d1[kBandGroupLanes];
    double neg_d2[kBandGroupLanes];
    /**
     * Product of the four factored-out numerator taps, squared because the
     * kernel accumulates squared output.
     */
    double output_scale_sq[kBandGroupLanes];
  };

  /**
   * Runs `frame` through one band group's four-stage cascades with zero
   * initial state and writes each lane's sum of squared outputs to
   * `out_sums`.
   */
  static void FilterGroupSumSquares(const BandGroup& group, const double* frame,
                                    size_t frame_size, double* out_sums);

  /**
   * The number of frequency bands to filter with. There will be this number
   * of bands in the spectrogram that is produced.
   */
  size_t num_bands_;

  /**
   * The lowest frequency value to include in the filter.
   */
  double min_freq_;

  std::vector<BandGroup> groups_;
};
}  // namespace Visqol

#endif  // VISQOL_INCLUDE_GAMMATONEFILTERBANK_H_
