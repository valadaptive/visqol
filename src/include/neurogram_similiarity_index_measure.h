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

#ifndef VISQOL_INCLUDE_NEUROGRAMSIMILARITYINDEXMEASURE_H
#define VISQOL_INCLUDE_NEUROGRAMSIMILARITYINDEXMEASURE_H

#include <vector>

#include "amatrix.h"
#include "image_patch_creator.h"
#include "patch_similarity_comparator.h"

namespace Visqol {

/**
 * Precomputed NSIM convolutions of one reference patch: the local means
 * conv(ref) and the local variances conv(ref .* ref) - conv(ref)^2.
 */
class RefPatchConv {
 public:
  void Init(const ImagePatch& ref_patch);
  const AMatrix<double>& mu() const { return mu_; }
  const AMatrix<double>& sigma_sq() const { return sigma_sq_; }

 private:
  AMatrix<double> mu_;
  AMatrix<double> sigma_sq_;
};

/**
 * Precomputed NSIM convolutions of the whole degraded spectrogram for the DP
 * patch search. Because the 3x3 convolution is local and its boundary is edge
 * replication, a patch's convolution at its *interior* columns reads exactly
 * the values of the whole-spectrogram convolution; only the patch's first and
 * last columns differ (they replicate the patch edge instead of reading the
 * real neighbor column). Those are precomputed per offset: column `o` of
 * left_* / right_* gives the values for the first / last column of the
 * patch_width-wide patch starting at offset `o`.
 */
class DegSpectrogramConv {
 public:
  void Init(const AMatrix<double>& spectrogram, size_t patch_width);
  size_t patch_width() const { return patch_width_; }
  const AMatrix<double>& mu() const { return mu_; }
  const AMatrix<double>& sigma_sq() const { return sigma_sq_; }
  const AMatrix<double>& left_mu() const { return left_mu_; }
  const AMatrix<double>& left_sigma_sq() const { return left_sigma_sq_; }
  const AMatrix<double>& right_mu() const { return right_mu_; }
  const AMatrix<double>& right_sigma_sq() const { return right_sigma_sq_; }

 private:
  size_t patch_width_ = 0;
  AMatrix<double> mu_;
  AMatrix<double> sigma_sq_;
  AMatrix<double> left_mu_;
  AMatrix<double> left_sigma_sq_;
  AMatrix<double> right_mu_;
  AMatrix<double> right_sigma_sq_;
};

/**
 * Provides a neurogram similarity index measure (NSIM) implementation for a
 * patch similarity comparator. NSIM is a distance metric, adapted from the
 * image processing technique called structural similarity (SSIM) and is here
 * used to compare two patches taken from the reference and degraded
 * spectrograms.
 */
class NeurogramSimiliarityIndexMeasure : public PatchSimilarityComparator {
 public:
  // Docs inherited from parent.
  PatchSimilarityResult MeasurePatchSimilarity(
      const ImagePatch& ref_patch, const ImagePatch& deg_patch) const override;

  // Docs inherited from parent. The search state is cached in this instance,
  // so SimilarityAtOffset() is not reentrant; the search is single-threaded
  // per VisqolManager::Run().
  void PrecomputeDegSpectrogramSearch(const AMatrix<double>& deg_spectrogram,
                                      size_t patch_width) override;
  void PrecomputeRefPatchSearch(const ImagePatch& ref_patch) override;
  double SimilarityAtOffset(const ImagePatch& ref_patch,
                            const AMatrix<double>& deg_spectrogram,
                            size_t offset) const override;

 private:
  /**
   * The intensity range used during NSIM calculations.
   */
  const double intensity_range_ = 1.0;

  /**
   * Cached DP-search precomputations, see RefPatchConv / DegSpectrogramConv.
   */
  RefPatchConv ref_conv_;
  DegSpectrogramConv deg_conv_;

  /**
   * Reusable buffers for SimilarityAtOffset(), sized by the Precompute
   * calls.
   */
  mutable AMatrix<double> search_product_;
  mutable AMatrix<double> search_conv_;
  mutable std::vector<double> search_row_sums_;
};
}  // namespace Visqol

#endif  // VISQOL_INCLUDE_NEUROGRAMSIMILARITYINDEXMEASURE_H
