# Dataset di prova

Questa cartella contiene le 800 immagini usate nella tesi, in modo che lo script possa essere eseguito e i risultati verificati. Le immagini sono un piccolo sottoinsieme di dataset pubblicati da terzi, ridistribuito a fini di studio e non commerciali: non rientrano nella licenza MIT del codice e restano soggette alle licenze dei dataset di origine, indicate qui sotto.

## Struttura

```
dataset/
  gruppo1_stylegan/             200 volti generati da StyleGAN (stylegan_0000.png ... stylegan_0199.png)
  gruppo2_reali_lfw/            200 foto reali di LFW (lfw_0000.jpg ... lfw_0199.jpg)
  gruppo3_reali_ffhq/           200 foto reali di FFHQ allineate (ffhq_0000.png ... ffhq_0199.png)
  gruppo4_stylegan_ritagliati/  200 volti del gruppo 1 ingranditi (lo script li ricrea se la cartella manca)
  registro_hash.csv             hash SHA-256 delle immagini dei gruppi 1-3
  registro_hash_gruppo4.csv     hash SHA-256 delle immagini del gruppo 4
  fonte_gruppo2.txt             provenienza delle immagini del gruppo 2
```

## Fonti

- **Gruppi 1 e 3**: dataset *140k Real and Fake Faces*, che riunisce 70.000 foto reali di FFHQ e 70.000 volti generati con la prima versione di StyleGAN, ridotti a 256x256 pixel (TheKernel01, Hugging Face: https://huggingface.co/datasets/TheKernel01/140k-Real-and-Fake-Faces). Il dataset FFHQ è distribuito da NVIDIA con licenza Creative Commons BY-NC-SA 4.0, e le singole foto sono state pubblicate su Flickr con licenze (CC BY 2.0, CC BY-NC 2.0, Public Domain Mark 1.0, CC0 1.0 o U.S. Government Works) che ne consentono l'uso e la ridistribuzione per fini non commerciali (https://github.com/NVlabs/ffhq-dataset). Per il dataset 140k Real and Fake Faces la pagina su Hugging Face indica una licenza Creative Commons senza specificarne la versione.
- **Gruppo 2**: Labeled Faces in the Wild (LFW), raccolta di foto di personaggi noti pubblicata dall'Università del Massachusetts a fini di ricerca (Huang et al., 2007), nella copia pubblicata su Hugging Face (https://huggingface.co/datasets/bitmind/lfw). La scheda non indica se si tratti della versione originale o di quella già allineata; in entrambi i casi l'inquadratura resta diversa da FFHQ. LFW non dichiara una licenza: le foto sono state raccolte da articoli di cronaca pubblicati sul web e i diritti restano ai rispettivi titolari.
- **Gruppo 4**: generato dallo script ingrandendo i volti del gruppo 1 del 5, 10, 15 o 20% rispetto al centro (50 volti per ciascun ingrandimento).

Per i gruppi 1, 2 e 3 sono state prese 200 immagini scelte a caso con un seme fisso (42, come annotato in `fonte_gruppo2.txt`) e poi rinominate. Per il gruppo 2 il file `fonte_gruppo2.txt` riporta, per ogni immagine, il nome del file originale in LFW; per il gruppo 4 il file `registro_hash_gruppo4.csv` indica l'immagine del gruppo 1 da cui deriva e l'ingrandimento applicato.

## Verifica

Il file `registro_hash.csv` contiene, per ogni immagine dei gruppi 1-3, il gruppo, il nome del file e il suo hash SHA-256. Prima dell'analisi lo script ricalcola gli hash e segnala ogni file mancante o diverso, così chi ricostruisce il dataset può controllare di avere esattamente le stesse immagini usate nella tesi.

Chi detiene i diritti su una di queste immagini e ne chiede la rimozione può aprire una segnalazione (Issues) nel repository.
