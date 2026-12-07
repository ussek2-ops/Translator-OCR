# Lokalny tłumacz EN → PL dla „translator OCR lokalny.pyw”

Nowa wersja programu tłumaczy na Twoim komputerze, bez limitów i bez internetu.
Oryginalny plik `translator OCR.pyw` pozostał bez zmian.

## Silniki tłumaczenia (Ustawienia → przycisk „Tlumacz: …”)

| Silnik | Jakość | Wymagania |
|---|---|---|
| **AI lokalny** (domyślny) – TranslateGemma od Google przez Ollama | najwyższa | ok. 3,3 GB na dysku, 8 GB RAM; z kartą graficzną działa szybko |
| **Argos offline** | średnia, za to bardzo szybki na CPU | `pip install argostranslate` (ok. 1 GB z zależnościami) |
| **Online** – dawny Google/MyMemory | dobra, ale z limitami | `pip install deep-translator` |

Przycisk „Zapas online: ON/OFF” decyduje, czy przy błędzie silnika lokalnego program ma się przełączyć na tłumacza online.

## Instalacja silnika „AI lokalny” (zalecane)

1. Pobierz i zainstaluj Ollama dla Windows: https://ollama.com/download
2. Otwórz Wiersz polecenia (cmd) i wpisz:
   ```
   ollama pull translategemma
   ```
   (jednorazowo pobiera model, ok. 3,3 GB)
3. Ollama uruchamia się sama z Windows (ikona w zasobniku). Program łączy się z nią pod adresem `http://127.0.0.1:11434`.
4. Uruchom `translator OCR lokalny.pyw`. Po załadowaniu OCR program od razu wczytuje model, a na pasku stanu pojawia się „Tlumacz gotowy (lokalny)”.

Jeśli masz mocną kartę graficzną (12 GB VRAM lub więcej), możesz wybrać większy, dokładniejszy model: `ollama pull translategemma:12b`.
Potem w pliku `%LOCALAPPDATA%\TlumaczEkranu\settings.json` ustaw `"ollama_model": "translategemma:12b"`.

## Instalacja silnika „Argos offline” (opcjonalnie)

```
pip install argostranslate
```
Przy pierwszym użyciu program sam pobierze model EN→PL (raz, potrzebny internet), a potem działa całkowicie offline.

## Pozostałe biblioteki (bez zmian)

```
pip install mss numpy pillow rapidocr_onnxruntime keyboard
```
`deep-translator` jest teraz potrzebne tylko do trybu online lub zapasu online.
