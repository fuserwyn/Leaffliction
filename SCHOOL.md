# Leaffliction в школе 42: обучение, сдача, защита

Шпаргалка: как обучить модель на школьном компе, сдать проект в vogsphere
и показать его на компе проверяющего.

## Как это устроено

| Где | Что лежит |
|---|---|
| git (GitHub и vogsphere) | код и `signature.txt` (sha1 архива) |
| `/sgoinfre/goinfre/Perso/fuserwyn/leaffliction-share/` | `learnings.zip`: модель, validation и аугментированные фото |

На защите проверяющий сверяет sha1 архива с `signature.txt` из git.
Если хеши не совпадают, ставится **0**.

- Архив кладётся в **s**goinfre. Это сетевой диск, его видят все компы школы.
  goinfre есть только на одном компе.
- Архив в git класть нельзя, `.gitignore` его не пропустит.
- Каждое обучение даёт новый архив с другим хешем. Поэтому обучение
  проходит **один раз, до сдачи**, а не на защите.

## 1. Подготовить школьный комп (один раз)

```bash
cd ~/Leaffliction
git pull
make school
```

`make school` ставит Python и torch (CPU-версия, около 1 ГБ) в sgoinfre и распаковывает
`leaves.zip` в `images/`. Обучения на этом шаге нет.
Если `leaves.zip` лежит не в проекте, укажите путь: `make school D=<путь>`.

## 2. Обучить

```bash
make train-school
```

- Обучение идёт на процессоре, около часа.
- Терминал можно закрыть. **Нельзя** выходить из сессии и перезагружать комп.
- `make train-log` снова показывает ход обучения. Если терминал закрывали,
  эта команда доделывает оставшиеся шаги.
- В конце должно быть `Validation accuracy: 0.9… on 1444 images` и `signature OK`.
- Скрипт спросит `commit and push signature.txt now? [y/N]`. Ответьте **y**.

Результат лежит в `/sgoinfre/goinfre/Perso/fuserwyn/leaffliction/data/learnings.zip`,
в проекте на него стоит ссылка `learnings.zip`.

## 3. Открыть архив проверяющему

```bash
make share
```

Архив копируется в `/sgoinfre/goinfre/Perso/fuserwyn/leaffliction-share/`.
Другие пользователи могут прочитать только эту папку, остальные ваши папки остаются закрытыми.

## 4. Запушить в vogsphere

URL возьмите на странице проекта в intra.

```bash
git remote add vog <URL vogsphere>
git push vog main
```

Если ветка не появилась в intra, значит там ждут `master`: `git push vog main:master`.

## 5. Перед локом: проверить, что всё совпадает

```bash
shasum /sgoinfre/goinfre/Perso/fuserwyn/leaffliction-share/learnings.zip
cat signature.txt
git log vog/main -1 -- signature.txt     # подпись есть в vogsphere
```

Хеш в первых двух строках должен быть одинаковым. После этого можно лочить команду.

## 6. Защита на компе проверяющего

```bash
git clone <URL vogsphere> leaffliction && cd leaffliction
make school               # найдёт архив на sgoinfre по sha1 из signature.txt
source .venv/bin/activate
make check-signature      # signature OK
```

`make school` у проверяющего в первый раз ставит Python и torch.
Это занимает несколько минут, поэтому лучше запустить заранее.

### Прогон по чек-листу

| Пункт | Команда |
|---|---|
| Подпись | `shasum learnings.zip \| diff - signature.txt` (пустой вывод = совпало) |
| Норма | `flake8 .` |
| Part 1 | `./Distribution.py images` |
| Part 2 | `./Augmentation.py "images/Apple_rust/image (1).JPG"` |
| Part 2, папка | `./Augmentation.py images`, затем `./Distribution.py augmented_directory` |
| Part 3 | `./Transformation.py "images/Apple_rust/image (1).JPG"` |
| Part 3, папка | `./Transformation.py -src images/Apple_rust -dst out -mask` |
| Part 4 | `./predict.py learnings/validation` (больше 100 картинок, точность выше 90%) |
| Unit tests | `./predict.py test_images` (их приносит проверяющий) |
| 3D-тур | `make visual`, затем открыть http://127.0.0.1:8042 |

## Что нельзя делать после лока

- `make train-school FORCE=1`: появится новый архив, и подпись перестанет совпадать.
- Удалять или менять `leaffliction-share/learnings.zip`.
- Править `signature.txt`.

`make purge` (уборка после защиты) удаляет только `.../leaffliction/`,
папку `leaffliction-share` он не трогает.

Перед защитой проверьте, что архив на месте:
`ls -la /sgoinfre/goinfre/Perso/fuserwyn/leaffliction-share/`.
Если в школе чистят sgoinfre, держите копию архива на флешке.

## Если что-то пошло не так

| Симптом | Что делать |
|---|---|
| `No space left on device`, home заполнен | `make free-home`, затем снова `make school`. Не запускайте `make install` и `pip install` без venv: CUDA-версия torch занимает около 3 ГБ. |
| `learnings.zip not found` | Архива нет ни в проекте, ни в `leaffliction-share`. Сначала шаги 2 и 3. |
| `signature MISMATCH` | Архив не тот, что подписан в git. Найдите правильный (`ls .../leaffliction/data/old/`) или обучите заново и запушьте подпись (только до лока). |
| Обучение оборвалось | `make train-log` покажет конец лога. Если подпись не записана, запустите `make train-school FORCE=1`. |
| `find` или `make` выдают ошибку на кавычках | Telegram превращает `"…"` в `«…»`. Набирайте кавычки руками. |
| `images/` пустая | `make school D=<путь к leaves.zip>` (найти файл: `find ~ -name leaves.zip`) |
