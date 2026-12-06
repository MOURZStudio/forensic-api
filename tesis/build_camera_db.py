"""
build_camera_db.py — membangun database merek/model kamera untuk analisis metadata tesis.

Sumber:
  1. Google Play "Supported devices" (daftar resmi perangkat Android bersertifikasi Google Play),
     https://storage.googleapis.com/play_public/supported_devices.csv
     Kolom Model = string yang ditulis perangkat Android ke tag EXIF "Model" (android.os.Build.MODEL).
  2. Daftar model iPhone/iPad (string EXIF "Model" yang ditulis kamera iOS), disusun manual
     dari halaman Apple "Identify your iPhone model" (https://support.apple.com/en-us/108044).
  3. Pola nama model kamera digital (Canon, Nikon, Sony, Fujifilm, dll.) dan aplikasi editing.

Keluaran: tesis/data/database_kamera.xlsx (bisa ditambah manual oleh peneliti).
Pemakaian: python tesis/build_camera_db.py path/ke/supported_devices.csv
"""
import os
import sys
import datetime as dt

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'data', 'database_kamera.xlsx')
TODAY = dt.date.today().isoformat()

# --- Alias merek: nilai tag EXIF "Make" (huruf kecil) -> merek kanonik + Retail Branding Google Play
BRANDS = [
    # make_exif, merek, retail_branding (dipisah ';'), jenis, catatan
    ('apple', 'Apple', '', 'smartphone', 'iPhone/iPad; Model ditulis "iPhone 15 Pro" dst.'),
    ('samsung', 'Samsung', 'Samsung', 'smartphone', 'Model kode SM-xxxx; Software = kode firmware berawalan kode model'),
    ('xiaomi', 'Xiaomi', 'Xiaomi;Redmi;POCO;Poco', 'smartphone', 'Ponsel Redmi/POCO umumnya menulis Make "Xiaomi"'),
    ('redmi', 'Xiaomi', 'Xiaomi;Redmi;POCO;Poco', 'smartphone', ''),
    ('poco', 'Xiaomi', 'Xiaomi;Redmi;POCO;Poco', 'smartphone', ''),
    ('oppo', 'OPPO', 'Oppo;OPPO', 'smartphone', 'Model kode CPHxxxx'),
    ('realme', 'realme', 'realme;Realme', 'smartphone', 'Model kode RMXxxxx'),
    ('vivo', 'vivo', 'Vivo;vivo', 'smartphone', 'Model kode Vxxxx'),
    ('iqoo', 'vivo', 'Vivo;vivo;iQOO', 'smartphone', ''),
    ('oneplus', 'OnePlus', 'OnePlus', 'smartphone', ''),
    ('huawei', 'Huawei', 'Huawei', 'smartphone', ''),
    ('honor', 'Honor', 'Honor;HONOR', 'smartphone', ''),
    ('google', 'Google', 'Google', 'smartphone', 'Pixel'),
    ('motorola', 'Motorola', 'Motorola', 'smartphone', ''),
    ('lge', 'LG', 'LGE', 'smartphone', ''),
    ('lg electronics', 'LG', 'LGE', 'smartphone', ''),
    ('sony', 'Sony', 'Sony;Sony Ericsson', 'smartphone/kamera', 'Xperia (Android) atau kamera Alpha/Cyber-shot'),
    ('asus', 'Asus', 'Asus', 'smartphone', ''),
    ('nokia', 'Nokia', 'Nokia;HMD Global', 'smartphone', 'Nokia Android (HMD) menulis model "Nokia X20" dst.; ponsel lawas (1100, 3310) tidak memiliki kamera EXIF'),
    ('hmd global', 'Nokia', 'Nokia;HMD Global', 'smartphone', ''),
    ('infinix', 'Infinix', 'Infinix', 'smartphone', ''),
    ('infinix mobility limited', 'Infinix', 'Infinix', 'smartphone', ''),
    ('tecno', 'Tecno', 'Tecno;TECNO', 'smartphone', ''),
    ('tecno mobile limited', 'Tecno', 'Tecno;TECNO', 'smartphone', ''),
    ('itel', 'itel', 'Itel;itel', 'smartphone', ''),
    ('zte', 'ZTE', 'ZTE', 'smartphone', ''),
    ('nubia', 'ZTE', 'ZTE;nubia', 'smartphone', ''),
    ('lenovo', 'Lenovo', 'Lenovo', 'smartphone', ''),
    ('htc', 'HTC', 'HTC', 'smartphone', ''),
    ('sharp', 'Sharp', 'Sharp', 'smartphone', ''),
    ('tcl', 'TCL', 'TCL;TCT (Alcatel)', 'smartphone', ''),
    ('alcatel', 'TCL', 'TCL;TCT (Alcatel)', 'smartphone', ''),
    ('nothing', 'Nothing', 'Nothing', 'smartphone', ''),
    ('fairphone', 'Fairphone', 'Fairphone', 'smartphone', ''),
    ('meizu', 'Meizu', 'Meizu', 'smartphone', ''),
    ('advan', 'Advan', 'Advan;ADVAN', 'smartphone', 'Merek lokal Indonesia'),
    ('evercoss', 'Evercoss', 'Evercoss;EVERCOSS', 'smartphone', 'Merek lokal Indonesia'),
    ('polytron', 'Polytron', 'Polytron;POLYTRON', 'smartphone', 'Merek lokal Indonesia'),
    ('smartfren', 'Smartfren', 'Smartfren;Andromax', 'smartphone', 'Merek lokal Indonesia'),
    # kamera digital (jarang untuk e-KYC tetapi EXIF sah)
    ('canon', 'Canon', '', 'kamera digital', 'Model "Canon EOS R6", "Canon PowerShot ..."'),
    ('nikon corporation', 'Nikon', '', 'kamera digital', 'Model "NIKON Z 6", "NIKON D750"'),
    ('nikon', 'Nikon', '', 'kamera digital', ''),
    ('fujifilm', 'Fujifilm', '', 'kamera digital', 'Model "X-T4", "X100V", "GFX100S"'),
    ('olympus corporation', 'Olympus/OM', '', 'kamera digital', ''),
    ('om digital solutions', 'Olympus/OM', '', 'kamera digital', ''),
    ('panasonic', 'Panasonic', 'Panasonic', 'kamera digital', 'Model "DC-S5", "DMC-GH4"'),
    ('leica camera ag', 'Leica', '', 'kamera digital', ''),
    ('ricoh imaging company, ltd.', 'Ricoh/Pentax', '', 'kamera digital', ''),
    ('pentax', 'Ricoh/Pentax', '', 'kamera digital', ''),
    ('gopro', 'GoPro', '', 'kamera aksi', 'Model "HERO11 Black"'),
    ('dji', 'DJI', '', 'kamera aksi/drone', 'Model "FC3582", "OsmoPocket3"'),
    ('insta360', 'Insta360', '', 'kamera aksi', ''),
]

# --- Apple: string EXIF Model, tahun rilis, iOS saat rilis, iOS maksimum (None = masih didukung)
APPLE = [
    ('iPhone', 2007, 1, 3), ('iPhone 3G', 2008, 2, 4), ('iPhone 3GS', 2009, 3, 6),
    ('iPhone 4', 2010, 4, 7), ('iPhone 4S', 2011, 5, 9), ('iPhone 5', 2012, 6, 10),
    ('iPhone 5c', 2013, 7, 10), ('iPhone 5s', 2013, 7, 12), ('iPhone 6', 2014, 8, 12),
    ('iPhone 6 Plus', 2014, 8, 12), ('iPhone 6s', 2015, 9, 15), ('iPhone 6s Plus', 2015, 9, 15),
    ('iPhone SE', 2016, 9, 15), ('iPhone 7', 2016, 10, 15), ('iPhone 7 Plus', 2016, 10, 15),
    ('iPhone 8', 2017, 11, 16), ('iPhone 8 Plus', 2017, 11, 16), ('iPhone X', 2017, 11, 16),
    ('iPhone XR', 2018, 12, 18), ('iPhone XS', 2018, 12, 18), ('iPhone XS Max', 2018, 12, 18),
    ('iPhone 11', 2019, 13, None), ('iPhone 11 Pro', 2019, 13, None), ('iPhone 11 Pro Max', 2019, 13, None),
    ('iPhone SE (2nd generation)', 2020, 13, None),
    ('iPhone 12 mini', 2020, 14, None), ('iPhone 12', 2020, 14, None), ('iPhone 12 Pro', 2020, 14, None),
    ('iPhone 12 Pro Max', 2020, 14, None),
    ('iPhone 13 mini', 2021, 15, None), ('iPhone 13', 2021, 15, None), ('iPhone 13 Pro', 2021, 15, None),
    ('iPhone 13 Pro Max', 2021, 15, None), ('iPhone SE (3rd generation)', 2022, 15, None),
    ('iPhone 14', 2022, 16, None), ('iPhone 14 Plus', 2022, 16, None), ('iPhone 14 Pro', 2022, 16, None),
    ('iPhone 14 Pro Max', 2022, 16, None),
    ('iPhone 15', 2023, 17, None), ('iPhone 15 Plus', 2023, 17, None), ('iPhone 15 Pro', 2023, 17, None),
    ('iPhone 15 Pro Max', 2023, 17, None),
    ('iPhone 16', 2024, 18, None), ('iPhone 16 Plus', 2024, 18, None), ('iPhone 16 Pro', 2024, 18, None),
    ('iPhone 16 Pro Max', 2024, 18, None), ('iPhone 16e', 2025, 18, None),
    ('iPhone 17', 2025, 26, None), ('iPhone 17 Pro', 2025, 26, None), ('iPhone 17 Pro Max', 2025, 26, None),
    ('iPhone Air', 2025, 26, None),
]
# iPad (kamera belakang/depan juga menulis EXIF "iPad ...")
IPAD_PATTERN = r'^iPad( (Pro|Air|mini))?( \(.*\))?.*$'

# --- Pola model kamera digital (regex, tidak peka huruf besar/kecil)
CAMERA_PATTERNS = [
    ('Canon', r'^canon (eos|powershot|ixus|ixy|digital ixus)\b', 'Canon EOS R6 Mark II'),
    ('Nikon', r'^nikon (z|d|coolpix|1 )\s?\w*', 'NIKON Z 6_2'),
    ('Fujifilm', r'^(x-?[a-z]?\d{1,3}[a-z]*|x100\w*|gfx\s?\d+\w*|finepix\b.*)$', 'X-T4'),
    ('Sony', r'^(ilce-\d+\w*|ilca-\d+\w*|dsc-\w+|zv-\w+|nex-\w+|slt-\w+|xq-\w+|so-\w+|xperia.*|g\d{4}|h\d{4}|j\d{4}|xq-\w+)$', 'ILCE-7M4'),
    ('Panasonic', r'^(dc-|dmc-)\w+', 'DC-S5M2'),
    ('Olympus/OM', r'^(e-m\d+.*|om-\d.*|e-p\w+|tg-\d+|pen-f)$', 'OM-1'),
    ('Leica', r'^leica .+', 'LEICA Q2'),
    ('Ricoh/Pentax', r'^(pentax .+|ricoh gr.*|gr (ii|iii)\w*)$', 'RICOH GR III'),
    ('GoPro', r'^hero\d{1,2}.*', 'HERO11 Black'),
    ('DJI', r'^(fc\d{3,4}\w*|osmo.*|osmopocket\w*|ac\d{3}|l\dd-\w+)$', 'FC3582'),
    ('Insta360', r'^insta360 .+', 'Insta360 X3'),
]

# --- Pola tag Software (firmware) per merek -> wajar
FIRMWARE_PATTERNS = [
    ('Apple', r'^\d{1,2}(\.\d{1,2}){0,2}$', 'Versi iOS, mis. "18.5"; harus dalam rentang iOS model'),
    ('Samsung', r'^{MODEL_NO_SM}[A-Z]{2,3}[A-Z0-9]{4,8}$', 'Kode firmware berawalan kode model tanpa "SM-", mis. S901EXXUBEXK5'),
    ('Google', r'^(HDR\+ ?\d.*|Pixel.*|.*google.*)$', 'mis. "HDR+ 1.0.540104767zd"'),
    ('Xiaomi', r'^(MIUI.*|HyperOS.*|[A-Z]{2}\d.*|V\d+\..*|.*camera.*)$', 'Sering kosong atau versi MIUI/HyperOS'),
    ('Umum', r'^[A-Za-z]{0,6}[\d][\w._\-]*$', 'Kode build/versi yang memuat angka'),
    ('Umum', r'.*(camera|android|hdr\+|mediatek|qualcomm|oneui|one ui|coloros|funtouch|originos|realme ui|oxygenos|magicos|harmonyos|emui|hios|xos).*', 'Penanda aplikasi kamera bawaan / OS ponsel'),
]

EDITING_SOFTWARE = [
    ('adobe', 'Adobe (Photoshop/Lightroom/Express/Firefly)'), ('photoshop', 'Adobe Photoshop'),
    ('lightroom', 'Adobe Lightroom'), ('firefly', 'Adobe Firefly (AI)'), ('gimp', 'GIMP'),
    ('canva', 'Canva'), ('picsart', 'PicsArt'), ('snapseed', 'Snapseed'), ('facetune', 'Facetune'),
    ('faceapp', 'FaceApp'), ('meitu', 'Meitu'), ('beautyplus', 'BeautyPlus'), ('youcam', 'YouCam'),
    ('b612', 'B612'), ('snow', 'SNOW'), ('ulike', 'Ulike'), ('lensa', 'Lensa'), ('remini', 'Remini (AI)'),
    ('pixnova', 'Pixnova (AI face swap)'), ('reface', 'Reface (AI face swap)'), ('deepswap', 'DeepSwap'),
    ('faceswap', 'FaceSwap'), ('roop', 'roop (face swap)'), ('facefusion', 'FaceFusion'),
    ('stable diffusion', 'Stable Diffusion'), ('midjourney', 'Midjourney'), ('dall', 'DALL·E'),
    ('polarr', 'Polarr'), ('vsco', 'VSCO'), ('pixlr', 'Pixlr'), ('fotor', 'Fotor'), ('affinity', 'Affinity Photo'),
    ('capture one', 'Capture One'), ('luminar', 'Luminar'), ('paint.net', 'Paint.NET'), ('paint', 'MS Paint'),
    ('photopea', 'Photopea'), ('picasa', 'Picasa'), ('acdsee', 'ACDSee'), ('exiftool', 'ExifTool (pengubah metadata)'),
    ('exif editor', 'Aplikasi pengubah EXIF'), ('metadata', 'Aplikasi pengubah metadata'),
    ('editor', 'Kata "editor"'), ('edit', 'Kata "edit"'), ('instax', 'Instax (aplikasi printer)'),
    ('instagram', 'Instagram'), ('whatsapp', 'WhatsApp'), ('telegram', 'Telegram'),
]


def main(csv_path):
    sd = pd.read_csv(csv_path, encoding='utf-16').fillna('')
    sd.columns = ['retail_branding', 'marketing_name', 'device', 'model']
    sd = sd[sd.model.str.strip() != ''].drop_duplicates(subset=['retail_branding', 'model'])
    sd['sumber'] = 'Google Play Supported Devices (unduh ' + TODAY + ')'
    sd = sd.sort_values(['retail_branding', 'model'])

    apple = pd.DataFrame(APPLE, columns=['model', 'tahun_rilis', 'ios_rilis', 'ios_maks'])
    apple.insert(0, 'merek', 'Apple')
    apple['ios_maks'] = apple['ios_maks'].astype('Int64')
    apple['sumber'] = 'Apple Support "Identify your iPhone model" (support.apple.com/en-us/108044); rentang iOS dari catatan rilis Apple'

    brands = pd.DataFrame(BRANDS, columns=['make_exif', 'merek', 'retail_branding_google_play', 'jenis', 'catatan'])
    cams = pd.DataFrame(CAMERA_PATTERNS, columns=['merek', 'pola_model_regex', 'contoh'])
    cams.loc[len(cams)] = ['Apple (iPad)', IPAD_PATTERN, 'iPad Pro (11-inch)']
    fw = pd.DataFrame(FIRMWARE_PATTERNS, columns=['merek', 'pola_software_regex', 'keterangan'])
    ed = pd.DataFrame(EDITING_SOFTWARE, columns=['kata_kunci', 'aplikasi'])

    info = pd.DataFrame({'Petunjuk': [
        'Database merek/model kamera untuk analisis metadata EXIF (tesis).',
        'Sheet Merek: nilai tag EXIF "Make" (huruf kecil) -> merek. Tambah baris bila ada merek baru.',
        'Sheet Model_Android: dari daftar resmi Google Play Supported Devices. Kolom "model" = tag EXIF Model.',
        'Sheet Model_Apple: string tag EXIF Model iPhone + tahun rilis + rentang versi iOS (kosong = masih didukung).',
        'Sheet Pola_Kamera: pola regex model kamera digital/aksi yang tidak tercantum satu per satu.',
        'Sheet Pola_Software: pola tag Software yang wajar (firmware/aplikasi kamera bawaan).',
        'Sheet Software_Editing: kata kunci tag Software yang menandakan aplikasi editing/AI.',
        'Menambah data: isi baris baru di sheet terkait, simpan, lalu jalankan ulang evaluate_tesis.py. Tidak perlu mengubah kode.',
        'Dibuat otomatis oleh tesis/build_camera_db.py pada ' + TODAY + '.',
    ]})
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with pd.ExcelWriter(OUT, engine='openpyxl') as xw:
        info.to_excel(xw, sheet_name='Petunjuk', index=False)
        brands.to_excel(xw, sheet_name='Merek', index=False)
        sd.to_excel(xw, sheet_name='Model_Android', index=False)
        apple.to_excel(xw, sheet_name='Model_Apple', index=False)
        cams.to_excel(xw, sheet_name='Pola_Kamera', index=False)
        fw.to_excel(xw, sheet_name='Pola_Software', index=False)
        ed.to_excel(xw, sheet_name='Software_Editing', index=False)
        for ws in xw.book.worksheets:
            ws.freeze_panes = 'A2'
            for col in ws.columns:
                width = min(60, max(len(str(c.value or '')) for c in list(col)[:200]) + 2)
                ws.column_dimensions[col[0].column_letter].width = width
            from openpyxl.styles import Font, PatternFill
            for c in ws[1]:
                c.font = Font(bold=True, color='FFFFFF'); c.fill = PatternFill('solid', fgColor='1F4E78')
    print('Tersimpan:', OUT, '| Android:', len(sd), '| Apple:', len(apple), '| merek alias:', len(brands))


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, 'sumber', 'supported_devices.csv'))
