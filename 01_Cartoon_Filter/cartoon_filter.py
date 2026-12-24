
import cv2
from pathlib import Path


# 取得目前程式所在資料夾
BASE_DIR = Path(__file__).resolve().parent

# 設定輸出資料夾
OUTPUT_DIR = BASE_DIR / "output"


def cartoon(fn_raw, edge='Canny'):

    # 讀取原始圖片（保留原本路徑）
    img = cv2.imread('C:/ocean.jpg')

    # 檢查圖片是否成功讀取
    if img is None:
        raise FileNotFoundError("無法讀取圖片：C:/ocean.jpg")

    # 圖片縮放
    height_M = 750
    height, width, _ = img.shape
    ratio = height_M / height
    width = int(width * ratio)
    height = height_M

    img_resize = cv2.resize(img, (width, height))

    # 轉換成灰階
    img_gray = cv2.cvtColor(img_resize, cv2.COLOR_BGR2GRAY)

    # 中值模糊
    img_blur = cv2.medianBlur(img_gray, 5)

    # 邊緣偵測
    if edge == 'Laplacian':
        img_edge = cv2.Laplacian(
            img_blur, cv2.CV_8U, ksize=5
        )

    elif edge == 'Scharr':
        img_edge1 = cv2.Scharr(img_gray, cv2.CV_8U, 1, 0)
        img_edge2 = cv2.Scharr(img_gray, cv2.CV_8U, 0, 1)
        img_edge = cv2.add(img_edge1, img_edge2)

    elif edge == 'Sobel':
        img_edge1 = cv2.Sobel(
            img_gray, cv2.CV_8U, 1, 0, ksize=3
        )
        img_edge2 = cv2.Sobel(
            img_gray, cv2.CV_8U, 0, 1, ksize=3
        )
        img_edge = cv2.add(img_edge1, img_edge2)

    else:
        img_edge = cv2.Canny(
            img_blur, 80, 160, apertureSize=3
        )

    # 二值化處理
    _, img_mask = cv2.threshold(
        img_edge, 100, 255, cv2.THRESH_BINARY_INV
    )

    # 灰階轉換成 BGR
    img_mask = cv2.cvtColor(img_mask, cv2.COLOR_GRAY2BGR)

    # 建立卡通濾鏡影像
    cartoon_img = img_resize.copy()

    # 進行 11 次雙邊濾波
    for _ in range(11):
        ksize, sigma_color, sigma_space = 21, 11, 11

        cartoon_img = cv2.bilateralFilter(
            cartoon_img,
            ksize,
            sigma_color,
            sigma_space
        )

    # 套用邊緣遮罩
    cartoon_img = cv2.bitwise_and(cartoon_img, img_mask)

    # 建立輸出資料夾
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # 設定輸出檔案路徑
    output_path = OUTPUT_DIR / f"cartoon-{fn_raw}"

    # 編碼並儲存圖片
    success, encoded_img = cv2.imencode(".jpg", cartoon_img)

    if not success:
        raise IOError("圖片編碼失敗")

    try:
        encoded_img.tofile(str(output_path))
    except OSError as e:
        raise IOError(f"圖片儲存失敗：{output_path}") from e

    print(f"圖片已儲存：{output_path}")

    # 顯示圖片
    cv2.imshow('cartoon-' + edge, cartoon_img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == '__main__':
    cartoon('img.jpg', edge='Canny')
