from kivy.core.window import Window
from kivy.lang import Builder
from kivy.properties import StringProperty, NumericProperty
from kivy.uix.screenmanager import Screen, ScreenManager
from kivy.clock import mainthread
from kivy.graphics.texture import Texture
from kivy.clock import Clock

from kivymd.app import MDApp
from kivymd.uix.filemanager import MDFileManager
from kivymd.toast import toast
from kivymd.uix.dialog import MDDialog
from kivymd.uix.textfield import MDTextField
from kivymd.uix.button import MDFlatButton

import cv2
import os, pathlib
import uuid
import numpy as np
import json

KV_FILE = "app.kv"

# Screens
class HomeScreen(Screen):
    pass

class ResultScreen(Screen):
    processed_image = StringProperty("")  # path to processed image to display
    coin_count = NumericProperty(0)
    detected_sum = StringProperty("—")  # placeholder for sum; string to allow "estimée" etc.

    def on_processed_image(self, instance, value):
        # load image from path and display
        if os.path.exists(value):
            self.ids.result_image.source = value
            self.ids.result_image.reload()

class RootManager(ScreenManager):
    pass

def find_coins_circles(image):
  gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
  gray = cv2.medianBlur(gray, 5)
  cercles = cv2.HoughCircles(gray, cv2.HOUGH_GRADIENT,
   dp=1,
    minDist=50,
    param1=30,
    param2=90,
    minRadius=110,
    maxRadius=160)
  return cercles

def draw_coins_circles(image, cercles):
  image = image.copy()
  if cercles is not None:
    circles = np.uint16(np.around(cercles))
    for circle in circles[0, :]:
        x, y, r = circle
        cv2.circle(image, (x, y), r, (31, 235, 254), 2)
        cv2.circle(image, (x, y), 2, (31, 235, 254), 3)  # Draw center
  return image

def comput_price_circles(image, cercles, pices_dic):
  result = image.copy()
  prix = 0
  result = draw_coins_circles(result, cercles)
  if cercles is not None:
    circles = np.uint16(np.around(cercles))
    for circle in circles[0, :]:
        x, y, r = circle
        #aire = np.pi * r**2
        for key in pices_dic.keys():
          ar = pices_dic[key][1][0]
          pr = pices_dic[key][1][1]
          if ar -pr <= r <= ar + pr:
            val = float(key)
            prix += val
            cv2.putText(result, f"{key}", (x-20, y), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)

    cv2.putText(result, f"Prix Total: {float(round(prix,2))} Euro", (100,100), cv2.FONT_HERSHEY_SIMPLEX, 2, (31, 235, 254), 2)

  return result, prix

PIECS = {
    "2":[(78071, 2500), (155,5)],
    "0.20":[(57227, 2000),(135,5)],
    "0.02":[(42061, 2000),(115,5)],
}

# Image processing helper
def process_image_detect_coins(input_path, output_path):
    """
    Simple coin detection:
    - read image
    - convert to gray, blur
    - adaptive threshold / Canny + findContours
    - filter contours by area
    - draw contours on a coloured copy
    Returns: number_of_coins (int)
    """
    img = cv2.imread(input_path)

    if img is None:
        raise FileNotFoundError(f"Cannot read image {input_path}")

    orig = img.copy()

    cercles = find_coins_circles(img)
    out, total_price = comput_price_circles(orig, cercles, PIECS)
    # save output
    cv2.imwrite(output_path, out)

    return total_price

class CameraScreen(Screen):
    frame_texture = None
    capture = None

    def on_enter(self):
        # Ouvrir la webcam
        self.capture = cv2.VideoCapture(0)
        if not self.capture.isOpened():
            toast("Impossible d'ouvrir la caméra.")
            app.back_to_home()
            return
        Clock.schedule_interval(self.update, 1.0 / 30.0)

    def on_leave(self):
        if self.capture:
            self.capture.release()
            self.capture = None
        Clock.unschedule(self.update)

    def update(self, dt):
        if self.capture is None:
            return
        ret, frame = self.capture.read()
        if not ret:
            return
        # convertir en texture Kivy
        buf = cv2.flip(frame, 0).tobytes()
        texture = Texture.create(size=(frame.shape[1], frame.shape[0]), colorfmt='bgr')
        texture.blit_buffer(buf, colorfmt='bgr', bufferfmt='ubyte')
        self.ids.camera_view.texture = texture
        self.current_frame = frame

    def capture_photo(self):
        if hasattr(self, 'current_frame'):
            tmpdir = pathlib.Path(__file__).parent.joinpath("temp")
            path = os.path.join(tmpdir, f"capture_{uuid.uuid4().hex}.jpg")
            cv2.imwrite(path, self.current_frame)
            toast("Photo capturée.")
            app.process_and_show(path)




class CoinCounterApp(MDApp):
    file_manager = None
    manager_open = False

    def build(self):
        global app
        app = self
        self.title = "Comptage de pièces — prototype"
        self.theme_cls.primary_palette = "BlueGray"
        self.theme_cls.theme_style = "Light"
        self.open_file_director = os.path.expanduser("~")
        Builder.load_file(KV_FILE)
        return RootManager()

    def on_start(self):
        # créer dossier temp si n'existe pas
        tmpdir = pathlib.Path(__file__).parent.joinpath("temp")
        tmpdir.mkdir(exist_ok=True)

        # MDFileManager pour importer image
        self.file_manager = MDFileManager(
            exit_manager=self.exit_manager,
            select_path=self.select_path,
            preview=True,
        )

    def open_file_manager(self):
        # ouvrir gestionnaire au dossier user
        home = os.path.expanduser( self.open_file_director)
        self.file_manager.show(home)
        self.manager_open = True

    def exit_manager(self, *args):
        self.file_manager.close()
        self.manager_open = False

    def select_path(self, path):
        self.exit_manager()
        toast(f"Fichier choisi : {path.split(os.sep)[-1]}")
        # lancer traitement et afficher écran résultat

        # enregistrer dernier dossier ouvert
        self.open_file_director = os.path.dirname(path)

        self.process_and_show(path)
    
    def take_photo(self):
        self.root.current = "camera"

    def show_error(self, message):
        MDDialog(title="Erreur", text=str(message), size_hint=(0.8, None), height=200).open()

    def process_and_show(self, image_path):
        """
        Exécute le traitement d'image et bascule sur l'écran résultat.
        """
        try:
            tmpdir = pathlib.Path(__file__).parent.joinpath("temp")
            out_path = os.path.join(tmpdir, f"processed_{uuid.uuid4().hex}.jpg")
            count = process_image_detect_coins(image_path, out_path)
            # mise à jour de l'écran résultat (doit se faire sur le thread principal)
            self.set_result_screen(out_path, count)
        except Exception as e:
            self.show_error(f"Erreur traitement : {e}")

    @mainthread
    def set_result_screen(self, processed_image_path, count):
        sm = self.root
        rs = sm.get_screen("result")
        rs.processed_image = processed_image_path
        rs.coin_count = float(np.round(count, 2))
        rs.detected_sum = "À définir"  # placeholder pour maintenant
        sm.current = "result"

    def back_to_home(self):
        self.root.current = "home"
    
    def export_image(self, source_path):
        """Ouvre un gestionnaire pour choisir où enregistrer l'image."""
        if not os.path.exists(source_path):
            self.show_error("Aucune image à exporter.")
            return

        # Ouvrir sélecteur de dossier
        self.export_source_path = source_path
        self.file_manager = MDFileManager(
            exit_manager=self.exit_export_manager,
            select_path=self.choose_export_destination,
            #ext=None,
            preview=False,
        )
        self.file_manager.show(os.path.expanduser(self.open_file_director))

    def exit_export_manager(self, *args):
        self.file_manager.close()

    def choose_export_destination(self, dest_dir):
        """Demande un nom de fichier puis copie."""
        self.exit_export_manager()
        if not os.path.isdir(dest_dir):
            toast("Choisis un dossier.")
            return

        # Boîte de dialogue pour nom du fichier
        self.name_field = MDTextField(
            hint_text="Nom du fichier (sans extension)",
            text="resultat_pieces"
        )

        self.dialog = MDDialog(
            title="Nom du fichier",
            type="custom",
            content_cls=self.name_field,
            buttons=[
                MDFlatButton(text="Annuler", on_release=lambda x: self.dialog.dismiss()),
                MDFlatButton(text="Enregistrer", on_release=lambda x: self.confirm_export(dest_dir)),
            ],
        )
        self.dialog.open()

    def confirm_export(self, dest_dir):
        self.dialog.dismiss()
        name = self.name_field.text.strip() or "resultat_pieces"
        ext = os.path.splitext(self.export_source_path)[1] or ".jpg"
        save_path = os.path.join(dest_dir, name + ext)
        try:
            import shutil
            shutil.copy2(self.export_source_path, save_path)
            toast(f"Image enregistrée : {save_path}")
        except Exception as e:
            self.show_error(f"Erreur lors de l'export : {e}")

if __name__ == "__main__":
    CoinCounterApp().run()
