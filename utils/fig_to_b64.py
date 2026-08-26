import io
import base64
import matplotlib
matplotlib.use('Agg')  # Headless backend (crucial for Docker/server environments)
import matplotlib.pyplot as plt

def fig_to_base64(fig) -> str:
    buffer = io.BytesIO()
    fig.savefig(buffer, format='png', bbox_inches='tight')
    buffer.seek(0)
    image_png = buffer.getvalue()
    buffer.close()
    plt.close(fig)
    return base64.b64encode(image_png).decode('utf-8')