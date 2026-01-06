import cv2
import numpy as np
import customtkinter as ctk
from PIL import Image, ImageTk
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

# --- Altura da mesa (bastão de referência) em metros ---
altura_mesa = 0.26

# --- Posição do bastão no frame inicial (em pixels) ---
bastao_topo_pixel = 400  # y do topo da mesa
bastao_base_pixel = 320  # y da altura inicial do objeto

# --- Calcular escala metros/pixel ---
pixel_distance = abs(bastao_topo_pixel - bastao_base_pixel)
escala_metros_por_pixel = altura_mesa / pixel_distance
print(f"Escala calculada: {escala_metros_por_pixel:.5f} metros/pixel")

# --- Configuração do CustomTkinter para tema moderno escuro ---
ctk.set_appearance_mode("Dark") 
ctk.set_default_color_theme("blue") 

# --- FUNÇÃO AUXILIAR: Configura a fonte global do Matplotlib para Arial ---
plt.rcParams['font.family'] = 'Arial'
plt.rcParams['font.sans-serif'] = ['Arial']
# ------------------------------------------------------------------------

# --- Função principal ---
def track_moving_object(video_path):
    prev_gray = None
    total_distance = 0
    object_positions = []
    stop_flag = False
    velocities = []
    v0_inicial = None 
    alcance_horizontal = 0.0

    cap = cv2.VideoCapture(video_path)
    ret, frame = cap.read()
    if not ret:
        print("Erro ao carregar o vídeo.")
        return

    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_time = 1 / fps

    # --- CustomTkinter GUI Setup ---
    root = ctk.CTk()
    root.title("Análise de Lançamento Físico")
    root.geometry("1200x800")
    
    # 1. Card do Vídeo
    video_card = ctk.CTkFrame(root) 
    video_card.grid(row=0, column=0, padx=20, pady=(20, 10), sticky="nsew")
    
    video_label = ctk.CTkLabel(video_card, text="", corner_radius=5)
    video_label.pack(fill="both", expand=True, padx=5, pady=5)

    # 2. Card do Gráfico (Contém o Gráfico e o novo Título CTK)
    graph_container = ctk.CTkFrame(root)
    graph_container.grid(row=1, column=0, padx=20, pady=(10, 20), sticky="nsew")
    
    # NOVO LABEL CTK PARA O TÍTULO DO GRÁFICO
    graph_title_label = ctk.CTkLabel(graph_container, 
                                     text="Gráfico de Lançamento Oblíquo Assimétrico",
                                     font=ctk.CTkFont(family="Arial", size=16, weight="bold"))
    graph_title_label.pack(pady=(5, 0)) # Espaçamento para o título

    # Frame interno para o Matplotlib (para borda arredondada)
    graph_card = ctk.CTkFrame(graph_container)
    graph_card.pack(fill="both", expand=True, padx=5, pady=5)
    
    plt.style.use('dark_background')
    figure = plt.Figure(figsize=(6, 4), dpi=100)
    ax = figure.add_subplot(111)
    
    figure.set_facecolor('#2b2b2b') 
    ax.set_facecolor('#2b2b2b')
    
    canvas = FigureCanvasTkAgg(figure, graph_card)
    canvas.get_tk_widget().pack(fill="both", expand=True)

    # 3. Card de Informações
    info_card = ctk.CTkFrame(root)
    info_card.grid(row=0, column=1, rowspan=2, padx=(0, 20), pady=20, sticky="nsew")
    
    title_label = ctk.CTkLabel(info_card, text="Resultados da Análise", 
                                font=ctk.CTkFont(family="Arial", size=22, weight="bold"))
    title_label.pack(pady=(15, 15))
    
    info_text = ctk.StringVar()
    info_label = ctk.CTkLabel(info_card, textvariable=info_text,
                              font=ctk.CTkFont(family="Arial", size=18), 
                              justify="left", 
                              wraplength=350)
    info_label.pack(fill="both", expand=True, padx=25, pady=20) 

    # --- Lógica de Trajetória e Rastreamento ---

    def plot_trajectory():
        if v0_inicial is None:
            ax.clear()
            ax.set_title("Aguardando V0...", color="white")
            figure.tight_layout()
            canvas.draw()
            return 0.0 
            
        v0 = v0_inicial * escala_metros_por_pixel
        theta = 30
        g = 9.81
        h0 = altura_mesa

        sin_theta = np.sin(np.radians(theta))
        cos_theta = np.cos(np.radians(theta))
        time_up = v0 * sin_theta / g
        h_max = h0 + (v0**2 * sin_theta**2) / (2 * g)
        time_down = np.sqrt(2 * h_max / g)
        time_of_flight = time_up + time_down
        
        alcance = v0 * cos_theta * time_of_flight

        times = np.linspace(0, time_of_flight, num=100)
        x = v0 * cos_theta * times
        y = h0 + v0 * sin_theta * times - 0.5 * g * times**2

        ax.clear()
        ax.plot(x, y, label="Lançamento Oblíquo", color="#2a78f3")
        
        ax.set_xlabel("Distância (m)", color="white", fontsize=12)
        ax.set_ylabel("Altura (m)", color="white", fontsize=12)
        
        ax.tick_params(colors='white', labelsize=10) 
        ax.grid(True, alpha=0.3)
        ax.legend()
        
        figure.tight_layout() 
        canvas.draw()
        
        return alcance 


    def update_frame():
        nonlocal prev_gray, total_distance
        nonlocal object_positions, stop_flag, velocities, v0_inicial, alcance_horizontal

        ret, frame = cap.read()
        if not ret:
            alcance_horizontal = plot_trajectory()
            
            total_distance_m = total_distance * escala_metros_por_pixel
            v0_mps = v0_inicial * escala_metros_por_pixel if v0_inicial is not None else 0
            
            # FORMATO FINAL
            info_text.set(f"Distância Total (percorrida no vídeo):\n{total_distance_m:.2f} m\n\n"
                          f"Distância até o Chão:\n{alcance_horizontal:.2f} m\n\n"
                          f"Velocidade Inicial:\n{v0_mps:.2f} m/s\n\n"
                          f"Altura Inicial:\n{altura_mesa:.2f} m\n\n"
                          f"Ângulo do Lançamento:\n30°")
            return

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

        if prev_gray is None:
            prev_gray = gray.copy()
            root.after(int(frame_time * 1000), update_frame)
            return

        # --- Detecção de movimento e cor (bola cinza claro) ---
        frame_diff = cv2.absdiff(prev_gray, gray)
        _, motion_mask = cv2.threshold(frame_diff, 10, 255, cv2.THRESH_BINARY)
        lower_hsv = np.array([0, 0, 150])
        upper_hsv = np.array([180, 50, 255])
        color_mask = cv2.inRange(hsv, lower_hsv, upper_hsv)
        combined_mask = cv2.bitwise_and(motion_mask, color_mask)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        combined_mask = cv2.morphologyEx(combined_mask, cv2.MORPH_CLOSE, kernel)
        combined_mask = cv2.morphologyEx(combined_mask, cv2.MORPH_OPEN, kernel)
        combined_mask = cv2.dilate(combined_mask, kernel, iterations=2)
        combined_mask = cv2.erode(combined_mask, kernel, iterations=1)

        # --- Encontrar maior contorno (objeto) ---
        contours, _ = cv2.findContours(combined_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        largest_contour = None
        max_area = 0
        for contour in contours:
            area = cv2.contourArea(contour)
            if 5 < area < 100: 
                if area > max_area:
                    max_area = area
                    largest_contour = contour

        if largest_contour is not None:
            (x, y, w, h) = cv2.boundingRect(largest_contour)
            center_x, center_y = x + w // 2, y + h // 2

            if object_positions:
                prev_x, prev_y = object_positions[-1]
                distance = np.linalg.norm([center_x - prev_x, center_y - prev_y])
                total_distance += distance

                velocity = distance / frame_time
                velocities.append(velocity)

                if v0_inicial is None:
                    v0_inicial = velocity

            object_positions.append((center_x, center_y))
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 255), 2)

        prev_gray = gray.copy()

        # --- Converter para metros ---
        total_distance_m = total_distance * escala_metros_por_pixel
        v0_mps = v0_inicial * escala_metros_por_pixel if v0_inicial is not None else 0

        # ATUALIZAÇÃO DA EXIBIÇÃO DURANTE O RASTREAMENTO
        info_text.set(f"Distância Total (percorrida no vídeo):\n{total_distance_m:.2f} m\n\n"
                      f"Distância até o Chão:\n{alcance_horizontal:.2f} m\n\n"
                      f"Velocidade Inicial:\n{v0_mps:.2f} m/s\n\n"
                      f"Altura Inicial:\n{altura_mesa:.2f} m\n\n"
                      f"Ângulo do Lançamento:\n30°")

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame_pil = Image.fromarray(frame_rgb)
        frame_tk = ImageTk.PhotoImage(image=frame_pil)
        video_label.imgtk = frame_tk
        video_label.configure(image=frame_tk)

        if not stop_flag:
            root.after(int(frame_time * 1000), update_frame)


    def on_close():
        nonlocal stop_flag
        stop_flag = True
        cap.release()
        root.destroy()

    # Botão Fechar
    close_button = ctk.CTkButton(root, text="Fechar Análise", command=on_close, 
                                 font=ctk.CTkFont(family="Arial", size=14, weight="bold"),
                                 fg_color="#e74c3c", hover_color="#c0392b")
    close_button.grid(row=2, column=0, columnspan=2, pady=20, sticky="e", padx=20)

    # Configuração de redimensionamento do layout
    root.grid_rowconfigure(0, weight=3)
    root.grid_rowconfigure(1, weight=2)
    root.grid_rowconfigure(2, weight=0)
    root.grid_columnconfigure(0, weight=3)
    root.grid_columnconfigure(1, weight=1)

    update_frame()
    root.mainloop()


# --- Chamar função ---
video_path = "video30.mp4"
track_moving_object(video_path)