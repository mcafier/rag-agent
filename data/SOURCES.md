# Sources

Default knowledge base: six open-access papers on computational pathology.
Each file is credited below with its licence. Where the licence allows
adaptations, the PDF has had its images removed (see "Modifications").

| File | Paper | Licence | Modified |
|---|---|---|---|
| Advances in Multiple Instance Learning.pdf | Wang et al., *Advances in Multiple Instance Learning for Whole Slide Image Analysis: Techniques, Challenges, and Future Directions*, arXiv:2408.09476 (2024). https://arxiv.org/abs/2408.09476 | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | No |
| Artificial Intelligence for Digital and Computational Pathology.pdf | Song et al., *Artificial Intelligence for Digital and Computational Pathology*, arXiv:2401.06148 (published in Nature Reviews Bioengineering, 2023). https://arxiv.org/abs/2401.06148 | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | Images removed |
| Impact of tissue staining and scanner variation.pdf | Chai et al., *Impact of tissue staining and scanner variation on the performance of pathology foundation models: a study of sarcomas and their mimics*, J Pathol Clin Res 12(2):e70080 (2026). https://doi.org/10.1002/2056-4538.70080 | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | Images removed |
| Prov-GigaPath.pdf | Xu et al., *A whole-slide foundation model for digital pathology from real-world data*, Nature 630 (2024). https://doi.org/10.1038/s41586-024-07441-w | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | Images removed |
| A clinical benchmark of public self-supervised pathology foundation models.pdf | Campanella et al., *A clinical benchmark of public self-supervised pathology foundation models*, Nature Communications (2025). https://doi.org/10.1038/s41467-025-58796-1 | [CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/) | No |
| PathOrchestra.pdf | Yan et al., *PathOrchestra: a comprehensive foundation model for computational pathology with over 100 diverse clinical-grade tasks*, npj Digital Medicine (2025). https://doi.org/10.1038/s41746-025-02027-w | [CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/) | No |

The two CC BY-NC-ND papers are included unmodified and are used here for a
non-commercial demonstration only. The ND licence forbids sharing adapted
versions, which is why they were not image-stripped.

## Modifications
Images were removed from three files with `scripts/strip_images.py`, which
keeps every page and checks that no character of the extracted text changes
(whitespace aside). Eleven line breaks inside diagram labels on pages 5, 14
and 26 of the Song et al. review differ. The pipeline reads text only, so
tables and figure contents are not searchable; captions are.
