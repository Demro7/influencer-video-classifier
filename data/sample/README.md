# Sample Media Dataset

This directory contains public-domain and permissively licensed test media used for zero-config offline execution, testing, and compliance evaluations of the Influencer Video Classifier.

## Sample Files

1. **`generic/sample_video.mp4`**
   - **Description**: A short video clip showing a person talking, used for face validation, landmarks validation, and expression tracking.
   - **Source**: Intel IoT DevKit Sample Videos Repository
   - **Source URL**: [GitHub intel-iot-devkit/sample-videos](https://github.com/intel-iot-devkit/sample-videos/raw/master/head-pose-face-detection-female.mp4)
   - **License**: [Creative Commons Attribution 4.0 International (CC-BY 4.0)](https://creativecommons.org/licenses/by/4.0/)
   - **Attribution**: Original clip provided by Intel Corporation as part of the OpenVINO Toolkit sample video assets.

2. **`alice/post_1001.mp4`**
   - **Description**: A copy of the CC-BY 4.0 sample video, mapped to the synthetic mock username `alice` to verify profile-to-folder mapping and local batch ingestion.
   - **Source**: Identical to `generic/sample_video.mp4`.
   - **License**: CC-BY 4.0 (Intel Corporation).

3. **`bob/post_1002.mp4`**
   - **Description**: A copy of the CC-BY 4.0 sample video, mapped to the synthetic mock username `bob` to verify profile-to-folder mapping and local batch ingestion.
   - **Source**: Identical to `generic/sample_video.mp4`.
   - **License**: CC-BY 4.0 (Intel Corporation).

## Synthetic Profile Alignment
The names `"alice"` and `"bob"` are fully synthetic placeholder handles used for pipeline testing. They do not model or reference any real social media profiles or clients from the production dataset.

## License Compatibility
Media licenses and code licenses are separate. The Creative Commons Attribution 4.0 International license governs the `.mp4` video files specifically, allowing free distribution and modification with attribution. This does not restrict or conflict with the MIT License of the code repository.
