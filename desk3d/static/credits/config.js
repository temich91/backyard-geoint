// Публичные файлы из desk3d/static/ доступны по адресу /assets/…
// Снимки из photo_dir в desk3d/config.yaml доступны по адресу /photos/…
export const credits = {
  authors: [
    { name: "Альберт Мисюков", caption: "Сбор датасета", portrait: "/assets/credits/author-1.jpg" },
    { name: "Артем Иванов", caption: "Создание и обучение модели", portrait: "/assets/credits/author-2.jpg" },
    { name: "Георгий Романов", caption: "Векторный поиск и обучение модели", portrait: "/assets/credits/author-3.jpg" },
    { name: "Камиль Асалхузин", caption: "Оценка качества", portrait: "/assets/credits/author-4.jpg" },
  ],
  // При пустом списке используем снимки поиска, фото из photo_dir или рисованные карточки.
  photos: [],
  music: { src: "/assets/credits/kryto2.mp3", volume: 0.34 },
};
