# Bulut Çoklu Mimari Karşılaştırma

Not: Ensemble için mimari başına seçim yalnız `dogrulama` setine göre yapılır.

Doğrulama lideri (tek model): **convnext_tiny_faz2_s7** (convnext_tiny, dar=83.7%)

| Model | Set | Kırpma | Top-1 | GA95 | Top-5 | 0.6 üstü kabulde doğru | Harf değili kabul | CPU ms | Boyut |
|---|---|---|---|---|---|---|---|---|---|
| convnext_tiny_faz2_s123 (convnext_tiny) | dogrulama | geniş | 138/166 = %83.1 | %77–88 | %93.4 | 135/155 | 1/22 | — | — |
| convnext_tiny_faz2_s123 (convnext_tiny) | dogrulama | dar | 134/166 = %80.7 | %74–86 | %94.6 | 134/156 | 1/22 | 35.9 ms | 106.3 MB |
| convnext_tiny_faz2_s123 (convnext_tiny) | yeni kaynak | geniş | 96/115 = %83.5 | %76–89 | %93.9 | 96/113 | 3/14 | — | — |
| convnext_tiny_faz2_s123 (convnext_tiny) | yeni kaynak | dar | 103/115 = %89.6 | %83–94 | %95.7 | 101/112 | 3/14 | 35.9 ms | 106.3 MB |
| convnext_tiny_faz2_s123 (convnext_tiny) | ayni yazma | geniş | 175/184 = %95.1 | %91–97 | %97.3 | 174/182 | 0/43 | — | — |
| convnext_tiny_faz2_s123 (convnext_tiny) | ayni yazma | dar | 174/184 = %94.6 | %90–97 | %97.3 | 174/180 | 0/43 | 35.9 ms | 106.3 MB |
| convnext_tiny_faz2_s123 (convnext_tiny) | yeni tas | geniş | 123/149 = %82.6 | %76–88 | %92.6 | 121/140 | 1/3 | — | — |
| convnext_tiny_faz2_s123 (convnext_tiny) | yeni tas | dar | 119/149 = %79.9 | %73–86 | %94.0 | 117/136 | 1/3 | 35.9 ms | 106.3 MB |
| convnext_tiny_faz2_s42 (convnext_tiny) | dogrulama | geniş | 138/166 = %83.1 | %77–88 | %93.4 | 138/155 | 2/22 | — | — |
| convnext_tiny_faz2_s42 (convnext_tiny) | dogrulama | dar | 138/166 = %83.1 | %77–88 | %93.4 | 137/153 | 2/22 | 45.2 ms | 106.3 MB |
| convnext_tiny_faz2_s42 (convnext_tiny) | yeni kaynak | geniş | 95/115 = %82.6 | %75–88 | %93.0 | 95/112 | 2/14 | — | — |
| convnext_tiny_faz2_s42 (convnext_tiny) | yeni kaynak | dar | 97/115 = %84.3 | %77–90 | %96.5 | 96/114 | 2/14 | 45.2 ms | 106.3 MB |
| convnext_tiny_faz2_s42 (convnext_tiny) | ayni yazma | geniş | 174/184 = %94.6 | %90–97 | %96.2 | 173/181 | 0/43 | — | — |
| convnext_tiny_faz2_s42 (convnext_tiny) | ayni yazma | dar | 173/184 = %94.0 | %90–97 | %96.7 | 173/180 | 0/43 | 45.2 ms | 106.3 MB |
| convnext_tiny_faz2_s42 (convnext_tiny) | yeni tas | geniş | 119/149 = %79.9 | %73–86 | %96.0 | 117/139 | 1/3 | — | — |
| convnext_tiny_faz2_s42 (convnext_tiny) | yeni tas | dar | 121/149 = %81.2 | %74–87 | %95.3 | 120/140 | 1/3 | 45.2 ms | 106.3 MB |
| convnext_tiny_faz2_s7 (convnext_tiny) | dogrulama | geniş | 142/166 = %85.5 | %79–90 | %93.4 | 139/160 | 1/22 | — | — |
| convnext_tiny_faz2_s7 (convnext_tiny) | dogrulama | dar | 139/166 = %83.7 | %77–89 | %92.8 | 139/155 | 2/22 | 51.4 ms | 106.3 MB |
| convnext_tiny_faz2_s7 (convnext_tiny) | yeni kaynak | geniş | 97/115 = %84.3 | %77–90 | %94.8 | 95/112 | 2/14 | — | — |
| convnext_tiny_faz2_s7 (convnext_tiny) | yeni kaynak | dar | 100/115 = %87.0 | %80–92 | %95.7 | 98/111 | 1/14 | 51.4 ms | 106.3 MB |
| convnext_tiny_faz2_s7 (convnext_tiny) | ayni yazma | geniş | 176/184 = %95.7 | %92–98 | %97.3 | 175/181 | 0/43 | — | — |
| convnext_tiny_faz2_s7 (convnext_tiny) | ayni yazma | dar | 176/184 = %95.7 | %92–98 | %97.3 | 175/179 | 0/43 | 51.4 ms | 106.3 MB |
| convnext_tiny_faz2_s7 (convnext_tiny) | yeni tas | geniş | 118/149 = %79.2 | %72–85 | %94.6 | 116/139 | 1/3 | — | — |
| convnext_tiny_faz2_s7 (convnext_tiny) | yeni tas | dar | 122/149 = %81.9 | %75–87 | %94.6 | 119/140 | 0/3 | 51.4 ms | 106.3 MB |
| mobilenet_v2_faz2_s123 (mobilenet_v2) | dogrulama | geniş | 132/166 = %79.5 | %73–85 | %94.6 | 114/127 | 0/22 | — | — |
| mobilenet_v2_faz2_s123 (mobilenet_v2) | dogrulama | dar | 134/166 = %80.7 | %74–86 | %94.0 | 119/134 | 0/22 | 19.1 ms | 8.9 MB |
| mobilenet_v2_faz2_s123 (mobilenet_v2) | yeni kaynak | geniş | 93/115 = %80.9 | %73–87 | %94.8 | 82/89 | 0/14 | — | — |
| mobilenet_v2_faz2_s123 (mobilenet_v2) | yeni kaynak | dar | 100/115 = %87.0 | %80–92 | %95.7 | 87/93 | 1/14 | 19.1 ms | 8.9 MB |
| mobilenet_v2_faz2_s123 (mobilenet_v2) | ayni yazma | geniş | 174/184 = %94.6 | %90–97 | %96.7 | 172/175 | 0/43 | — | — |
| mobilenet_v2_faz2_s123 (mobilenet_v2) | ayni yazma | dar | 174/184 = %94.6 | %90–97 | %96.7 | 172/176 | 0/43 | 19.1 ms | 8.9 MB |
| mobilenet_v2_faz2_s123 (mobilenet_v2) | yeni tas | geniş | 107/149 = %71.8 | %64–78 | %96.0 | 96/109 | 0/3 | — | — |
| mobilenet_v2_faz2_s123 (mobilenet_v2) | yeni tas | dar | 111/149 = %74.5 | %67–81 | %95.3 | 95/108 | 0/3 | 19.1 ms | 8.9 MB |
| mobilenet_v2_faz2_s42 (mobilenet_v2) | dogrulama | geniş | 128/166 = %77.1 | %70–83 | %94.0 | 109/121 | 0/22 | — | — |
| mobilenet_v2_faz2_s42 (mobilenet_v2) | dogrulama | dar | 120/166 = %72.3 | %65–79 | %95.2 | 108/124 | 0/22 | 17.3 ms | 8.9 MB |
| mobilenet_v2_faz2_s42 (mobilenet_v2) | yeni kaynak | geniş | 92/115 = %80.0 | %72–86 | %93.0 | 77/84 | 1/14 | — | — |
| mobilenet_v2_faz2_s42 (mobilenet_v2) | yeni kaynak | dar | 91/115 = %79.1 | %71–86 | %96.5 | 83/92 | 1/14 | 17.3 ms | 8.9 MB |
| mobilenet_v2_faz2_s42 (mobilenet_v2) | ayni yazma | geniş | 172/184 = %93.5 | %89–96 | %97.3 | 169/173 | 0/43 | — | — |
| mobilenet_v2_faz2_s42 (mobilenet_v2) | ayni yazma | dar | 173/184 = %94.0 | %90–97 | %97.8 | 172/175 | 0/43 | 17.3 ms | 8.9 MB |
| mobilenet_v2_faz2_s42 (mobilenet_v2) | yeni tas | geniş | 113/149 = %75.8 | %68–82 | %91.9 | 91/102 | 0/3 | — | — |
| mobilenet_v2_faz2_s42 (mobilenet_v2) | yeni tas | dar | 117/149 = %78.5 | %71–84 | %94.0 | 101/109 | 1/3 | 17.3 ms | 8.9 MB |
| mobilenet_v2_faz2_s7 (mobilenet_v2) | dogrulama | geniş | 132/166 = %79.5 | %73–85 | %94.0 | 115/126 | 0/22 | — | — |
| mobilenet_v2_faz2_s7 (mobilenet_v2) | dogrulama | dar | 126/166 = %75.9 | %69–82 | %91.6 | 114/127 | 0/22 | 16.7 ms | 8.9 MB |
| mobilenet_v2_faz2_s7 (mobilenet_v2) | yeni kaynak | geniş | 90/115 = %78.3 | %70–85 | %95.7 | 74/81 | 1/14 | — | — |
| mobilenet_v2_faz2_s7 (mobilenet_v2) | yeni kaynak | dar | 93/115 = %80.9 | %73–87 | %97.4 | 82/87 | 1/14 | 16.7 ms | 8.9 MB |
| mobilenet_v2_faz2_s7 (mobilenet_v2) | ayni yazma | geniş | 177/184 = %96.2 | %92–98 | %96.7 | 171/172 | 0/43 | — | — |
| mobilenet_v2_faz2_s7 (mobilenet_v2) | ayni yazma | dar | 175/184 = %95.1 | %91–97 | %96.7 | 171/174 | 0/43 | 16.7 ms | 8.9 MB |
| mobilenet_v2_faz2_s7 (mobilenet_v2) | yeni tas | geniş | 106/149 = %71.1 | %63–78 | %94.0 | 84/95 | 0/3 | — | — |
| mobilenet_v2_faz2_s7 (mobilenet_v2) | yeni tas | dar | 111/149 = %74.5 | %67–81 | %94.6 | 87/96 | 1/3 | 16.7 ms | 8.9 MB |
| swin_t_faz2_s42 (swin_t) | dogrulama | geniş | 134/166 = %80.7 | %74–86 | %94.0 | 125/144 | 1/22 | — | — |
| swin_t_faz2_s42 (swin_t) | dogrulama | dar | 135/166 = %81.3 | %75–87 | %95.2 | 127/142 | 2/22 | 50.6 ms | 105.4 MB |
| swin_t_faz2_s42 (swin_t) | yeni kaynak | geniş | 92/115 = %80.0 | %72–86 | %93.9 | 89/103 | 1/14 | — | — |
| swin_t_faz2_s42 (swin_t) | yeni kaynak | dar | 96/115 = %83.5 | %76–89 | %94.8 | 90/103 | 2/14 | 50.6 ms | 105.4 MB |
| swin_t_faz2_s42 (swin_t) | ayni yazma | geniş | 173/184 = %94.0 | %90–97 | %97.8 | 170/178 | 1/43 | — | — |
| swin_t_faz2_s42 (swin_t) | ayni yazma | dar | 172/184 = %93.5 | %89–96 | %97.3 | 172/179 | 1/43 | 50.6 ms | 105.4 MB |
| swin_t_faz2_s42 (swin_t) | yeni tas | geniş | 114/149 = %76.5 | %69–83 | %94.0 | 109/132 | 0/3 | — | — |
| swin_t_faz2_s42 (swin_t) | yeni tas | dar | 117/149 = %78.5 | %71–84 | %96.6 | 108/128 | 0/3 | 50.6 ms | 105.4 MB |
| convnext_tiny ortalaması (3 model) | dogrulama | geniş | 143/166 = %86.1 | %80–91 | %95.2 | 135/147 | 0/22 | — | — |
| convnext_tiny ortalaması (3 model) | dogrulama | dar | 140/166 = %84.3 | %78–89 | %94.6 | 138/151 | 2/22 | — | — |
| convnext_tiny ortalaması (3 model) | yeni kaynak | geniş | 98/115 = %85.2 | %78–91 | %95.7 | 93/106 | 0/14 | — | — |
| convnext_tiny ortalaması (3 model) | yeni kaynak | dar | 100/115 = %87.0 | %80–92 | %96.5 | 95/105 | 0/14 | — | — |
| convnext_tiny ortalaması (3 model) | ayni yazma | geniş | 175/184 = %95.1 | %91–97 | %97.3 | 174/177 | 0/43 | — | — |
| convnext_tiny ortalaması (3 model) | ayni yazma | dar | 175/184 = %95.1 | %91–97 | %97.3 | 172/173 | 0/43 | — | — |
| convnext_tiny ortalaması (3 model) | yeni tas | geniş | 125/149 = %83.9 | %77–89 | %95.3 | 119/127 | 1/3 | — | — |
| convnext_tiny ortalaması (3 model) | yeni tas | dar | 128/149 = %85.9 | %79–91 | %96.0 | 122/133 | 0/3 | — | — |
| mobilenet_v2 ortalaması (3 model) | dogrulama | geniş | 132/166 = %79.5 | %73–85 | %94.6 | 110/118 | 0/22 | — | — |
| mobilenet_v2 ortalaması (3 model) | dogrulama | dar | 128/166 = %77.1 | %70–83 | %94.6 | 113/123 | 0/22 | — | — |
| mobilenet_v2 ortalaması (3 model) | yeni kaynak | geniş | 92/115 = %80.0 | %72–86 | %96.5 | 79/81 | 0/14 | — | — |
| mobilenet_v2 ortalaması (3 model) | yeni kaynak | dar | 99/115 = %86.1 | %79–91 | %97.4 | 84/85 | 0/14 | — | — |
| mobilenet_v2 ortalaması (3 model) | ayni yazma | geniş | 176/184 = %95.7 | %92–98 | %96.7 | 170/171 | 0/43 | — | — |
| mobilenet_v2 ortalaması (3 model) | ayni yazma | dar | 175/184 = %95.1 | %91–97 | %96.7 | 171/174 | 0/43 | — | — |
| mobilenet_v2 ortalaması (3 model) | yeni tas | geniş | 118/149 = %79.2 | %72–85 | %96.0 | 83/87 | 0/3 | — | — |
| mobilenet_v2 ortalaması (3 model) | yeni tas | dar | 123/149 = %82.6 | %76–88 | %96.6 | 88/93 | 0/3 | — | — |
| en iyi mimariler ortalaması (3 mimari) | dogrulama | geniş | 141/166 = %84.9 | %79–90 | %96.4 | 126/133 | 0/22 | — | — |
| en iyi mimariler ortalaması (3 mimari) | dogrulama | dar | 142/166 = %85.5 | %79–90 | %95.8 | 129/139 | 2/22 | — | — |
| en iyi mimariler ortalaması (3 mimari) | yeni kaynak | geniş | 99/115 = %86.1 | %79–91 | %96.5 | 85/90 | 0/14 | — | — |
| en iyi mimariler ortalaması (3 mimari) | yeni kaynak | dar | 98/115 = %85.2 | %78–91 | %96.5 | 90/94 | 0/14 | — | — |
| en iyi mimariler ortalaması (3 mimari) | ayni yazma | geniş | 176/184 = %95.7 | %92–98 | %97.3 | 173/177 | 0/43 | — | — |
| en iyi mimariler ortalaması (3 mimari) | ayni yazma | dar | 177/184 = %96.2 | %92–98 | %97.3 | 172/175 | 0/43 | — | — |
| en iyi mimariler ortalaması (3 mimari) | yeni tas | geniş | 125/149 = %83.9 | %77–89 | %98.0 | 101/106 | 0/3 | — | — |
| en iyi mimariler ortalaması (3 mimari) | yeni tas | dar | 122/149 = %81.9 | %75–87 | %96.6 | 110/117 | 0/3 | — | — |

## Doğrulama setinde en sık karışan harfler (lider model, dar)

| Gerçek | Tahmin | Adet |
|---|---|---|
| m_nopolar | vowel_o_u | 3 |
| vowel_a_e | invalid_hard_negative | 2 |
| vowel_i_i | s_front | 2 |
| c_nopolar | invalid_hard_negative | 2 |
| sh_nopolar | l_front | 2 |
| t_front | m_nopolar | 1 |
| m_nopolar | vowel_oe_ue | 1 |
| n_front | vowel_i_i | 1 |
| t_back | invalid_hard_negative | 1 |
| b_front | b_back | 1 |
