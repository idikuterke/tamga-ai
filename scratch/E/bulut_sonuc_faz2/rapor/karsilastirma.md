# Bulut Çoklu Mimari Karşılaştırma

Not: Ensemble için mimari başına seçim yalnız `dogrulama` setine göre yapılır.

Doğrulama lideri (tek model): **convnext_tiny_faz2_s42** (convnext_tiny, dar=83.1%)

| Model | Set | Kırpma | Top-1 | GA95 | Top-5 | 0.6 üstü kabulde doğru | Harf değili kabul | CPU ms | Boyut |
|---|---|---|---|---|---|---|---|---|---|
| convnext_tiny_faz2_s42 (convnext_tiny) | dogrulama | geniş | 138/166 = %83.1 | %77–88 | %93.4 | 138/155 | 2/22 | — | — |
| convnext_tiny_faz2_s42 (convnext_tiny) | dogrulama | dar | 138/166 = %83.1 | %77–88 | %93.4 | 137/153 | 2/22 | 38.9 ms | 106.3 MB |
| convnext_tiny_faz2_s42 (convnext_tiny) | yeni kaynak | geniş | 95/115 = %82.6 | %75–88 | %93.0 | 95/112 | 2/14 | — | — |
| convnext_tiny_faz2_s42 (convnext_tiny) | yeni kaynak | dar | 97/115 = %84.3 | %77–90 | %96.5 | 96/114 | 2/14 | 38.9 ms | 106.3 MB |
| convnext_tiny_faz2_s42 (convnext_tiny) | ayni yazma | geniş | 174/184 = %94.6 | %90–97 | %96.2 | 173/181 | 0/43 | — | — |
| convnext_tiny_faz2_s42 (convnext_tiny) | ayni yazma | dar | 173/184 = %94.0 | %90–97 | %96.7 | 173/180 | 0/43 | 38.9 ms | 106.3 MB |
| convnext_tiny_faz2_s42 (convnext_tiny) | yeni tas | geniş | 119/149 = %79.9 | %73–86 | %96.0 | 117/139 | 1/3 | — | — |
| convnext_tiny_faz2_s42 (convnext_tiny) | yeni tas | dar | 121/149 = %81.2 | %74–87 | %95.3 | 120/140 | 1/3 | 38.9 ms | 106.3 MB |
| mobilenet_v2_faz2_s123 (mobilenet_v2) | dogrulama | geniş | 132/166 = %79.5 | %73–85 | %94.6 | 114/127 | 0/22 | — | — |
| mobilenet_v2_faz2_s123 (mobilenet_v2) | dogrulama | dar | 134/166 = %80.7 | %74–86 | %94.0 | 119/134 | 0/22 | 15.6 ms | 8.9 MB |
| mobilenet_v2_faz2_s123 (mobilenet_v2) | yeni kaynak | geniş | 93/115 = %80.9 | %73–87 | %94.8 | 82/89 | 0/14 | — | — |
| mobilenet_v2_faz2_s123 (mobilenet_v2) | yeni kaynak | dar | 100/115 = %87.0 | %80–92 | %95.7 | 87/93 | 1/14 | 15.6 ms | 8.9 MB |
| mobilenet_v2_faz2_s123 (mobilenet_v2) | ayni yazma | geniş | 174/184 = %94.6 | %90–97 | %96.7 | 172/175 | 0/43 | — | — |
| mobilenet_v2_faz2_s123 (mobilenet_v2) | ayni yazma | dar | 174/184 = %94.6 | %90–97 | %96.7 | 172/176 | 0/43 | 15.6 ms | 8.9 MB |
| mobilenet_v2_faz2_s123 (mobilenet_v2) | yeni tas | geniş | 107/149 = %71.8 | %64–78 | %96.0 | 96/109 | 0/3 | — | — |
| mobilenet_v2_faz2_s123 (mobilenet_v2) | yeni tas | dar | 111/149 = %74.5 | %67–81 | %95.3 | 95/108 | 0/3 | 15.6 ms | 8.9 MB |
| mobilenet_v2_faz2_s42 (mobilenet_v2) | dogrulama | geniş | 128/166 = %77.1 | %70–83 | %94.0 | 109/121 | 0/22 | — | — |
| mobilenet_v2_faz2_s42 (mobilenet_v2) | dogrulama | dar | 120/166 = %72.3 | %65–79 | %95.2 | 108/124 | 0/22 | 15.8 ms | 8.9 MB |
| mobilenet_v2_faz2_s42 (mobilenet_v2) | yeni kaynak | geniş | 92/115 = %80.0 | %72–86 | %93.0 | 77/84 | 1/14 | — | — |
| mobilenet_v2_faz2_s42 (mobilenet_v2) | yeni kaynak | dar | 91/115 = %79.1 | %71–86 | %96.5 | 83/92 | 1/14 | 15.8 ms | 8.9 MB |
| mobilenet_v2_faz2_s42 (mobilenet_v2) | ayni yazma | geniş | 172/184 = %93.5 | %89–96 | %97.3 | 169/173 | 0/43 | — | — |
| mobilenet_v2_faz2_s42 (mobilenet_v2) | ayni yazma | dar | 173/184 = %94.0 | %90–97 | %97.8 | 172/175 | 0/43 | 15.8 ms | 8.9 MB |
| mobilenet_v2_faz2_s42 (mobilenet_v2) | yeni tas | geniş | 113/149 = %75.8 | %68–82 | %91.9 | 91/102 | 0/3 | — | — |
| mobilenet_v2_faz2_s42 (mobilenet_v2) | yeni tas | dar | 117/149 = %78.5 | %71–84 | %94.0 | 101/109 | 1/3 | 15.8 ms | 8.9 MB |
| mobilenet_v2_faz2_s7 (mobilenet_v2) | dogrulama | geniş | 132/166 = %79.5 | %73–85 | %94.0 | 115/126 | 0/22 | — | — |
| mobilenet_v2_faz2_s7 (mobilenet_v2) | dogrulama | dar | 126/166 = %75.9 | %69–82 | %91.6 | 114/127 | 0/22 | 15.1 ms | 8.9 MB |
| mobilenet_v2_faz2_s7 (mobilenet_v2) | yeni kaynak | geniş | 90/115 = %78.3 | %70–85 | %95.7 | 74/81 | 1/14 | — | — |
| mobilenet_v2_faz2_s7 (mobilenet_v2) | yeni kaynak | dar | 93/115 = %80.9 | %73–87 | %97.4 | 82/87 | 1/14 | 15.1 ms | 8.9 MB |
| mobilenet_v2_faz2_s7 (mobilenet_v2) | ayni yazma | geniş | 177/184 = %96.2 | %92–98 | %96.7 | 171/172 | 0/43 | — | — |
| mobilenet_v2_faz2_s7 (mobilenet_v2) | ayni yazma | dar | 175/184 = %95.1 | %91–97 | %96.7 | 171/174 | 0/43 | 15.1 ms | 8.9 MB |
| mobilenet_v2_faz2_s7 (mobilenet_v2) | yeni tas | geniş | 106/149 = %71.1 | %63–78 | %94.0 | 84/95 | 0/3 | — | — |
| mobilenet_v2_faz2_s7 (mobilenet_v2) | yeni tas | dar | 111/149 = %74.5 | %67–81 | %94.6 | 87/96 | 1/3 | 15.1 ms | 8.9 MB |
| mobilenet_v2 ortalaması (3 model) | dogrulama | geniş | 132/166 = %79.5 | %73–85 | %94.6 | 110/118 | 0/22 | — | — |
| mobilenet_v2 ortalaması (3 model) | dogrulama | dar | 128/166 = %77.1 | %70–83 | %94.6 | 113/123 | 0/22 | — | — |
| mobilenet_v2 ortalaması (3 model) | yeni kaynak | geniş | 92/115 = %80.0 | %72–86 | %96.5 | 79/81 | 0/14 | — | — |
| mobilenet_v2 ortalaması (3 model) | yeni kaynak | dar | 99/115 = %86.1 | %79–91 | %97.4 | 84/85 | 0/14 | — | — |
| mobilenet_v2 ortalaması (3 model) | ayni yazma | geniş | 176/184 = %95.7 | %92–98 | %96.7 | 170/171 | 0/43 | — | — |
| mobilenet_v2 ortalaması (3 model) | ayni yazma | dar | 175/184 = %95.1 | %91–97 | %96.7 | 171/174 | 0/43 | — | — |
| mobilenet_v2 ortalaması (3 model) | yeni tas | geniş | 118/149 = %79.2 | %72–85 | %96.0 | 83/87 | 0/3 | — | — |
| mobilenet_v2 ortalaması (3 model) | yeni tas | dar | 123/149 = %82.6 | %76–88 | %96.6 | 88/93 | 0/3 | — | — |
| en iyi mimariler ortalaması (2 mimari) | dogrulama | geniş | 138/166 = %83.1 | %77–88 | %94.0 | 125/133 | 0/22 | — | — |
| en iyi mimariler ortalaması (2 mimari) | dogrulama | dar | 139/166 = %83.7 | %77–89 | %95.2 | 126/136 | 1/22 | — | — |
| en iyi mimariler ortalaması (2 mimari) | yeni kaynak | geniş | 97/115 = %84.3 | %77–90 | %93.9 | 87/92 | 1/14 | — | — |
| en iyi mimariler ortalaması (2 mimari) | yeni kaynak | dar | 98/115 = %85.2 | %78–91 | %95.7 | 91/97 | 1/14 | — | — |
| en iyi mimariler ortalaması (2 mimari) | ayni yazma | geniş | 176/184 = %95.7 | %92–98 | %96.2 | 172/176 | 0/43 | — | — |
| en iyi mimariler ortalaması (2 mimari) | ayni yazma | dar | 174/184 = %94.6 | %90–97 | %96.7 | 172/173 | 0/43 | — | — |
| en iyi mimariler ortalaması (2 mimari) | yeni tas | geniş | 124/149 = %83.2 | %76–88 | %97.3 | 98/108 | 1/3 | — | — |
| en iyi mimariler ortalaması (2 mimari) | yeni tas | dar | 123/149 = %82.6 | %76–88 | %96.6 | 102/113 | 0/3 | — | — |

## Doğrulama setinde en sık karışan harfler (lider model, dar)

| Gerçek | Tahmin | Adet |
|---|---|---|
| vowel_i_i | s_front | 2 |
| vowel_oe_ue | invalid_hard_negative | 2 |
| c_nopolar | invalid_hard_negative | 2 |
| sh_nopolar | l_front | 2 |
| vowel_oe_ue | g_back | 1 |
| t_front | invalid_hard_negative | 1 |
| m_nopolar | vowel_oe_ue | 1 |
| n_front | vowel_oe_ue | 1 |
| vowel_a_e | g_back | 1 |
| vowel_a_e | g_front | 1 |
