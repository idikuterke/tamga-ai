# Bulut Çoklu Mimari Karşılaştırma

Not: Ensemble için mimari başına seçim yalnız `dogrulama` setine göre yapılır.

Doğrulama lideri (tek model): **mobilenet_v2_s123** (mobilenet_v2, dar=94.8%)

| Model | Set | Kırpma | Top-1 | GA95 | Top-5 | 0.6 üstü kabulde doğru | Harf değili kabul | CPU ms | Boyut |
|---|---|---|---|---|---|---|---|---|---|
| convnext_tiny_s42 (convnext_tiny) | dogrulama | geniş | 90/96 = %93.8 | %87–97 | %96.9 | 89/95 | 0/18 | — | — |
| convnext_tiny_s42 (convnext_tiny) | dogrulama | dar | 89/96 = %92.7 | %86–96 | %97.9 | 89/93 | 1/18 | 174.0 ms | 106.3 MB |
| convnext_tiny_s42 (convnext_tiny) | yeni kaynak | geniş | 88/115 = %76.5 | %68–83 | %93.0 | 87/108 | 2/14 | — | — |
| convnext_tiny_s42 (convnext_tiny) | yeni kaynak | dar | 90/115 = %78.3 | %70–85 | %94.8 | 90/110 | 3/14 | 174.0 ms | 106.3 MB |
| convnext_tiny_s42 (convnext_tiny) | ayni yazma | geniş | 173/184 = %94.0 | %90–97 | %97.3 | 172/180 | 0/43 | — | — |
| convnext_tiny_s42 (convnext_tiny) | ayni yazma | dar | 173/184 = %94.0 | %90–97 | %97.3 | 172/178 | 0/43 | 174.0 ms | 106.3 MB |
| convnext_tiny_s7 (convnext_tiny) | dogrulama | geniş | 91/96 = %94.8 | %88–98 | %99.0 | 89/94 | 1/18 | — | — |
| convnext_tiny_s7 (convnext_tiny) | dogrulama | dar | 89/96 = %92.7 | %86–96 | %97.9 | 89/93 | 1/18 | 126.8 ms | 106.3 MB |
| convnext_tiny_s7 (convnext_tiny) | yeni kaynak | geniş | 89/115 = %77.4 | %69–84 | %91.3 | 86/107 | 0/14 | — | — |
| convnext_tiny_s7 (convnext_tiny) | yeni kaynak | dar | 94/115 = %81.7 | %74–88 | %93.0 | 93/110 | 2/14 | 126.8 ms | 106.3 MB |
| convnext_tiny_s7 (convnext_tiny) | ayni yazma | geniş | 174/184 = %94.6 | %90–97 | %96.7 | 174/180 | 0/43 | — | — |
| convnext_tiny_s7 (convnext_tiny) | ayni yazma | dar | 175/184 = %95.1 | %91–97 | %96.2 | 172/177 | 0/43 | 126.8 ms | 106.3 MB |
| efficientnet_v2_s_s42 (efficientnet_v2_s) | dogrulama | geniş | 89/96 = %92.7 | %86–96 | %95.8 | 88/92 | 0/18 | — | — |
| efficientnet_v2_s_s42 (efficientnet_v2_s) | dogrulama | dar | 88/96 = %91.7 | %84–96 | %99.0 | 88/94 | 2/18 | 123.4 ms | 78.0 MB |
| efficientnet_v2_s_s42 (efficientnet_v2_s) | yeni kaynak | geniş | 87/115 = %75.7 | %67–83 | %93.0 | 83/97 | 1/14 | — | — |
| efficientnet_v2_s_s42 (efficientnet_v2_s) | yeni kaynak | dar | 89/115 = %77.4 | %69–84 | %96.5 | 87/103 | 2/14 | 123.4 ms | 78.0 MB |
| efficientnet_v2_s_s42 (efficientnet_v2_s) | ayni yazma | geniş | 172/184 = %93.5 | %89–96 | %96.7 | 172/180 | 0/43 | — | — |
| efficientnet_v2_s_s42 (efficientnet_v2_s) | ayni yazma | dar | 172/184 = %93.5 | %89–96 | %96.7 | 172/179 | 0/43 | 123.4 ms | 78.0 MB |
| mobilenet_v2_s123 (mobilenet_v2) | dogrulama | geniş | 91/96 = %94.8 | %88–98 | %96.9 | 81/84 | 0/18 | — | — |
| mobilenet_v2_s123 (mobilenet_v2) | dogrulama | dar | 91/96 = %94.8 | %88–98 | %97.9 | 83/85 | 0/18 | 24.9 ms | 8.9 MB |
| mobilenet_v2_s123 (mobilenet_v2) | yeni kaynak | geniş | 91/115 = %79.1 | %71–86 | %93.9 | 67/69 | 0/14 | — | — |
| mobilenet_v2_s123 (mobilenet_v2) | yeni kaynak | dar | 95/115 = %82.6 | %75–88 | %94.8 | 79/83 | 0/14 | 24.9 ms | 8.9 MB |
| mobilenet_v2_s123 (mobilenet_v2) | ayni yazma | geniş | 174/184 = %94.6 | %90–97 | %95.7 | 171/175 | 0/43 | — | — |
| mobilenet_v2_s123 (mobilenet_v2) | ayni yazma | dar | 174/184 = %94.6 | %90–97 | %96.2 | 170/173 | 0/43 | 24.9 ms | 8.9 MB |
| mobilenet_v2_s42 (mobilenet_v2) | dogrulama | geniş | 87/96 = %90.6 | %83–95 | %96.9 | 80/83 | 0/18 | — | — |
| mobilenet_v2_s42 (mobilenet_v2) | dogrulama | dar | 85/96 = %88.5 | %81–93 | %99.0 | 81/85 | 0/18 | 26.7 ms | 8.9 MB |
| mobilenet_v2_s42 (mobilenet_v2) | yeni kaynak | geniş | 85/115 = %73.9 | %65–81 | %89.6 | 62/64 | 1/14 | — | — |
| mobilenet_v2_s42 (mobilenet_v2) | yeni kaynak | dar | 91/115 = %79.1 | %71–86 | %93.0 | 77/80 | 1/14 | 26.7 ms | 8.9 MB |
| mobilenet_v2_s42 (mobilenet_v2) | ayni yazma | geniş | 175/184 = %95.1 | %91–97 | %96.2 | 173/175 | 0/43 | — | — |
| mobilenet_v2_s42 (mobilenet_v2) | ayni yazma | dar | 174/184 = %94.6 | %90–97 | %96.2 | 170/173 | 0/43 | 26.7 ms | 8.9 MB |
| mobilenet_v2_s7 (mobilenet_v2) | dogrulama | geniş | 88/96 = %91.7 | %84–96 | %95.8 | 80/83 | 0/18 | — | — |
| mobilenet_v2_s7 (mobilenet_v2) | dogrulama | dar | 88/96 = %91.7 | %84–96 | %95.8 | 84/88 | 0/18 | 33.1 ms | 8.9 MB |
| mobilenet_v2_s7 (mobilenet_v2) | yeni kaynak | geniş | 83/115 = %72.2 | %63–80 | %92.2 | 68/70 | 0/14 | — | — |
| mobilenet_v2_s7 (mobilenet_v2) | yeni kaynak | dar | 87/115 = %75.7 | %67–83 | %93.9 | 71/73 | 0/14 | 33.1 ms | 8.9 MB |
| mobilenet_v2_s7 (mobilenet_v2) | ayni yazma | geniş | 172/184 = %93.5 | %89–96 | %96.2 | 169/173 | 0/43 | — | — |
| mobilenet_v2_s7 (mobilenet_v2) | ayni yazma | dar | 172/184 = %93.5 | %89–96 | %97.8 | 169/172 | 0/43 | 33.1 ms | 8.9 MB |
| resnet34_s42 (resnet34) | dogrulama | geniş | 83/96 = %86.5 | %78–92 | %93.8 | 79/86 | 0/18 | — | — |
| resnet34_s42 (resnet34) | dogrulama | dar | 82/96 = %85.4 | %77–91 | %97.9 | 79/86 | 0/18 | 105.7 ms | 81.4 MB |
| resnet34_s42 (resnet34) | yeni kaynak | geniş | 85/115 = %73.9 | %65–81 | %91.3 | 74/85 | 0/14 | — | — |
| resnet34_s42 (resnet34) | yeni kaynak | dar | 88/115 = %76.5 | %68–83 | %93.9 | 81/92 | 0/14 | 105.7 ms | 81.4 MB |
| resnet34_s42 (resnet34) | ayni yazma | geniş | 171/184 = %92.9 | %88–96 | %96.7 | 170/172 | 0/43 | — | — |
| resnet34_s42 (resnet34) | ayni yazma | dar | 172/184 = %93.5 | %89–96 | %96.2 | 171/174 | 0/43 | 105.7 ms | 81.4 MB |
| swin_t_s42 (swin_t) | dogrulama | geniş | 90/96 = %93.8 | %87–97 | %97.9 | 89/94 | 2/18 | — | — |
| swin_t_s42 (swin_t) | dogrulama | dar | 89/96 = %92.7 | %86–96 | %97.9 | 89/95 | 2/18 | 159.1 ms | 105.4 MB |
| swin_t_s42 (swin_t) | yeni kaynak | geniş | 93/115 = %80.9 | %73–87 | %93.0 | 93/107 | 1/14 | — | — |
| swin_t_s42 (swin_t) | yeni kaynak | dar | 95/115 = %82.6 | %75–88 | %95.7 | 93/105 | 0/14 | 159.1 ms | 105.4 MB |
| swin_t_s42 (swin_t) | ayni yazma | geniş | 173/184 = %94.0 | %90–97 | %97.3 | 171/178 | 0/43 | — | — |
| swin_t_s42 (swin_t) | ayni yazma | dar | 172/184 = %93.5 | %89–96 | %97.8 | 171/176 | 0/43 | 159.1 ms | 105.4 MB |
| convnext_tiny ortalaması (2 model) | dogrulama | geniş | 91/96 = %94.8 | %88–98 | %97.9 | 89/92 | 0/18 | — | — |
| convnext_tiny ortalaması (2 model) | dogrulama | dar | 90/96 = %93.8 | %87–97 | %99.0 | 88/90 | 0/18 | — | — |
| convnext_tiny ortalaması (2 model) | yeni kaynak | geniş | 93/115 = %80.9 | %73–87 | %94.8 | 82/93 | 1/14 | — | — |
| convnext_tiny ortalaması (2 model) | yeni kaynak | dar | 98/115 = %85.2 | %78–91 | %93.9 | 85/93 | 1/14 | — | — |
| convnext_tiny ortalaması (2 model) | ayni yazma | geniş | 174/184 = %94.6 | %90–97 | %97.3 | 173/177 | 0/43 | — | — |
| convnext_tiny ortalaması (2 model) | ayni yazma | dar | 174/184 = %94.6 | %90–97 | %96.7 | 173/174 | 0/43 | — | — |
| mobilenet_v2 ortalaması (3 model) | dogrulama | geniş | 90/96 = %93.8 | %87–97 | %97.9 | 80/83 | 0/18 | — | — |
| mobilenet_v2 ortalaması (3 model) | dogrulama | dar | 89/96 = %92.7 | %86–96 | %99.0 | 82/85 | 0/18 | — | — |
| mobilenet_v2 ortalaması (3 model) | yeni kaynak | geniş | 89/115 = %77.4 | %69–84 | %94.8 | 61/62 | 0/14 | — | — |
| mobilenet_v2 ortalaması (3 model) | yeni kaynak | dar | 97/115 = %84.3 | %77–90 | %95.7 | 75/78 | 0/14 | — | — |
| mobilenet_v2 ortalaması (3 model) | ayni yazma | geniş | 174/184 = %94.6 | %90–97 | %96.2 | 170/172 | 0/43 | — | — |
| mobilenet_v2 ortalaması (3 model) | ayni yazma | dar | 174/184 = %94.6 | %90–97 | %96.2 | 169/171 | 0/43 | — | — |
| en iyi mimariler ortalaması (5 mimari) | dogrulama | geniş | 91/96 = %94.8 | %88–98 | %97.9 | 84/87 | 0/18 | — | — |
| en iyi mimariler ortalaması (5 mimari) | dogrulama | dar | 90/96 = %93.8 | %87–97 | %99.0 | 86/89 | 0/18 | — | — |
| en iyi mimariler ortalaması (5 mimari) | yeni kaynak | geniş | 93/115 = %80.9 | %73–87 | %96.5 | 78/83 | 0/14 | — | — |
| en iyi mimariler ortalaması (5 mimari) | yeni kaynak | dar | 98/115 = %85.2 | %78–91 | %97.4 | 84/87 | 0/14 | — | — |
| en iyi mimariler ortalaması (5 mimari) | ayni yazma | geniş | 174/184 = %94.6 | %90–97 | %96.7 | 171/173 | 0/43 | — | — |
| en iyi mimariler ortalaması (5 mimari) | ayni yazma | dar | 174/184 = %94.6 | %90–97 | %96.7 | 172/174 | 0/43 | — | — |

## Doğrulama setinde en sık karışan harfler (lider model, dar)

| Gerçek | Tahmin | Adet |
|---|---|---|
| m_nopolar | vowel_o_u | 1 |
| syllable_ok | vowel_a_e | 1 |
| ng_nopolar | l_back | 1 |
| b_back | b_front | 1 |
| r_front | l_front | 1 |
