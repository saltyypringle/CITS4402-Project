import tkinter as tk
from src.gui import FaceProjectGUI


def main():
    root = tk.Tk()
    app = FaceProjectGUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()