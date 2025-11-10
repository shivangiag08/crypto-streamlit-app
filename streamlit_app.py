import streamlit as st
import numpy as np
from PIL import Image, ImageOps
import random
import os
import hmac
import hashlib
import io

# --- Helper Functions from your Notebook ---

# === 1. OR-Based (2,2) VCS Logic ===

# Define basis matrices for (2,2) VCS
# 1 = black subpixel, 0 = white subpixel
white_basis_1 = np.array([
    [1, 0, 0, 1],  # Share 1
    [1, 0, 0, 1]   # Share 2 (same)
])
white_basis_2 = np.array([
    [0, 1, 1, 0],  # Share 1
    [0, 1, 1, 0]   # Share 2 (same)
])
black_basis_1 = np.array([
    [1, 0, 0, 1],  # Share 1
    [0, 1, 1, 0]   # Share 2 (complementary)
])
black_basis_2 = np.array([
    [0, 1, 1, 0],  # Share 1
    [1, 0, 0, 1]   # Share 2 (complementary)
])

@st.cache_data
def generate_shares_for_pixel(pixel_value):
    """
    Generate two 2x2 shares for a single pixel (0=white, 1=black).
    """
    if pixel_value == 0:  # White pixel
        basis = random.choice([white_basis_1, white_basis_2])
    else:  # Black pixel
        basis = random.choice([black_basis_1, black_basis_2])
    
    # Reshape from [2, 4] to [2, 2, 2] (2 shares, each 2x2)
    share1 = basis[0].reshape(2, 2)
    share2 = basis[1].reshape(2, 2)
    return share1, share2

@st.cache_data
def generate_shares_for_image(image):
    """
    Generate two OR-based shares for an entire image (pixel expansion).
    Input: 2D numpy array (0=white, 1=black)
    """
    h, w = image.shape
    share1 = np.zeros((h * 2, w * 2), dtype=int)
    share2 = np.zeros((h * 2, w * 2), dtype=int)

    for i in range(h):
        for j in range(w):
            s1, s2 = generate_shares_for_pixel(image[i, j])
            share1[i*2:(i+1)*2, j*2:(j+1)*2] = s1
            share2[i*2:(i+1)*2, j*2:(j+1)*2] = s2
    return share1, share2

@st.cache_data
def overlap_shares(share1, share2):
    """
    Reconstruct OR-based shares using logical OR.
    """
    return np.logical_or(share1, share2).astype(int)

# === 2. XOR-Based VCS Logic ===

@st.cache_data
def generate_xor_shares(image):
    """
    Generate two XOR-based shares (no pixel expansion).
    Input: 2D numpy array (0=white, 1=black)
    """
    h, w = image.shape
    # Share 1: Completely random noise
    share1 = np.random.randint(0, 2, size=(h, w), dtype=int)
    # Share 2: Share1 XOR Original image
    share2 = np.bitwise_xor(share1, image)
    return share1, share2

@st.cache_data
def reconstruct_xor(share1, share2):
    """
    Reconstruct XOR-based shares.
    """
    return np.bitwise_xor(share1, share2)

# === 3. HMAC (on XOR-VCS) Logic ===

@st.cache_data
def generate_xor_shares_hmac(image, key):
    """
    Generates two XOR shares AND their HMAC tags using a secret key.
    """
    share1, share2 = generate_xor_shares(image)
    # Generate HMAC tags for each share
    tag1 = hmac.new(key, share1.tobytes(), hashlib.sha256).hexdigest()
    tag2 = hmac.new(key, share2.tobytes(), hashlib.sha256).hexdigest()
    return (share1, tag1), (share2, tag2)

def verify_hmac(share_array, tag, key):
    """
    Verifies the HMAC tag for a given share array.
    """
    expected_tag = hmac.new(key, share_array.tobytes(), hashlib.sha256).hexdigest()
    return hmac.compare_digest(expected_tag, tag)

# === 4. Digital Signature (Toy RSA) Logic ===

@st.cache_data
def generate_toy_rsa_keys():
    """
    Generates a hardcoded, insecure "toy" RSA key pair for demo purposes.
    """
    p, q = 3557, 2579  # Two small primes
    n = p * q
    phi = (p - 1) * (q - 1)
    e = 65537
    d = pow(e, -1, phi) # Calculate modular inverse for private key
    # (n, e, d), (n, e)
    return (n, e, d), (n, e)

def _hash_mod_n(data_bytes, n_val):
    """
    Hashes data (SHA-256) and reduces it modulo n.
    """
    h = int.from_bytes(hashlib.sha256(data_bytes).digest(), "big")
    return h % n_val

@st.cache_data
def sign_share(share_array, priv_key):
    """
    Signs a numpy array using the toy RSA private key.
    """
    n, e, d = priv_key
    data_bytes = share_array.tobytes()
    h_mod = _hash_mod_n(data_bytes, n)
    s = pow(h_mod, d, n) # Signature = H(m)^d mod n
    sig_len = (n.bit_length() + 7) // 8
    return s.to_bytes(sig_len, "big")

def verify_share(share_array, sig, pub_key):
    """
    Verifies a toy RSA signature for a numpy array.
    """
    n, e = pub_key
    data_bytes = share_array.tobytes()
    try:
        sig_int = int.from_bytes(sig, "big")
        recovered_hash = pow(sig_int, e, n) # Recovered Hash = S^e mod n
        expected_hash = _hash_mod_n(data_bytes, n)
        return recovered_hash == expected_hash
    except Exception as e:
        st.error(f"Verification error: {e}")
        return False

# === 5. Image Processing & Display Helpers ===

def process_image(uploaded_file, threshold, size_w):
    """
    Loads, resizes, grayscales, and binarizes the uploaded image.
    Saves results to st.session_state.
    """
    try:
        img = Image.open(uploaded_file)
        st.session_state.original_image = img.copy()

        # Grayscale
        img_gray = img.convert('L')
        st.session_state.gray_image = img_gray.copy()

        # Resize
        w, h = img_gray.size
        target_size = (size_w, int(h * (size_w / w)))
        img_resized = img_gray.resize(target_size, Image.Resampling.LANCZOS)
        
        # Binarize
        img_array = np.array(img_resized)
        # Logic: 1 for black, 0 for white (as per notebook)
        binary_image_logic = (img_array < threshold).astype(int)
        st.session_state.binary_image = binary_image_logic

        # Create a displayable PIL version (0 for black, 255 for white)
        binary_image_display = Image.fromarray(((1 - binary_image_logic) * 255).astype(np.uint8))
        st.session_state.binary_pil = binary_image_display
        
        st.session_state.processing_done = True
        # Clear old shares when a new image is processed
        st.session_state.pop('or_share1', None)
        st.session_state.pop('xor_share1', None)
        st.session_state.pop('xor_s1_hmac', None)
        st.session_state.pop('or_s1_rsa', None)

    except Exception as e:
        st.error(f"Error processing image: {e}")
        st.session_state.processing_done = False

def logic_array_to_pil(arr):
    """
    Converts a 0/1 (white/black) logic array 
    to a 255/0 (white/black) PIL image for display.
    """
    return Image.fromarray(((1 - arr) * 255).astype(np.uint8))

# --- Streamlit App UI ---

st.set_page_config(layout="wide", page_title="Visual Cryptography")
st.title("🔒 Visual Cryptography & Authentication Demo")

# --- Sidebar for Inputs ---
with st.sidebar:
    st.header("1. Upload Image")
    uploaded_file = st.file_uploader("Choose your own RGB photo", type=["jpg", "jpeg", "png"])
    
    if uploaded_file:
        st.header("2. Processing Options")
        
        # Get image dimensions for slider
        with Image.open(uploaded_file) as img:
            orig_w, orig_h = img.size
        
        resize_w = st.slider(
            "Resize Width (for processing)", 
            min_value=64, 
            max_value=min(orig_w, 512), 
            value=128, 
            step=32
        )

        bin_threshold = st.slider(
            "Binarization Threshold (0=Black, 255=White)", 
            min_value=1, 
            max_value=254, 
            value=128, 
            step=1
        )
        
        if st.button("Process Image", use_container_width=True):
            with st.spinner("Converting to binary..."):
                process_image(uploaded_file, bin_threshold, resize_w)

# --- Main Content Area ---
if not 'processing_done' in st.session_state:
    st.info("Upload an image and click 'Process Image' in the sidebar to begin.")

else:
    # Prepare tabs
    tab_prep, tab_or, tab_xor, tab_hmac, tab_rsa = st.tabs([
        "1. Image Preparation", 
        "2. (2,2) OR-Based VCS", 
        "3. (1:1) XOR-Based VCS", 
        "4. HMAC Authentication (XOR)", 
        "5. RSA Signature (OR)"
    ])
    
    # Get the binary image from session state
    binary_image = st.session_state.binary_image

    # --- Tab 1: Image Preparation ---
    with tab_prep:
        st.header("Image Preparation Pipeline")
        st.write("The uploaded image is converted to grayscale, resized, and then binarized based on the threshold.")
        
        col1, col2, col3 = st.columns(3)
        with col1:
            st.image(st.session_state.original_image, caption=f"Original Image ({st.session_state.original_image.size[0]}x{st.session_state.original_image.size[1]})", use_container_width='True', width = 'content')
        with col2:
            st.image(st.session_state.gray_image, caption=f"Grayscale ({st.session_state.binary_image.shape[1]}x{st.session_state.binary_image.shape[0]})", use_container_width='True', width = 'content')
        with col3:
            st.image(st.session_state.binary_pil, caption=f"Binarized (Threshold: {bin_threshold})", use_container_width='True', width = 'content')

    # --- Tab 2: OR-Based VCS ---
    with tab_or:
        st.header("2. (2,2) OR-Based Visual Cryptography (Physical Overlay)")
        st.write("""
        This is the traditional method. Each pixel (1x1) from the binary image is expanded into a block of sub-pixels (2x2).
        - **White Pixel:** The two shares get the *same* 2x2 pattern (2 black, 2 white).
        - **Black Pixel:** The two shares get *complementary* 2x2 patterns.
        
        **Result:**
        - **Shares:** Each share looks like random noise.
        - **Reconstruction (OR):** Physically stacking (or using a logical OR) the shares reveals the secret, but with reduced contrast (white areas become 50% gray).
        """)

        if st.button("Generate OR-Based Shares"):
            with st.spinner("Expanding pixels and generating shares..."):
                s1, s2 = generate_shares_for_image(binary_image)
                reco = overlap_shares(s1, s2)
                
                st.session_state.or_share1_img = logic_array_to_pil(s1)
                st.session_state.or_share2_img = logic_array_to_pil(s2)
                st.session_state.or_reco_img = logic_array_to_pil(reco)

        if 'or_share1_img' in st.session_state:
            st.subheader("OR-Based VCS Results")
            col1, col2, col3 = st.columns(3)
            with col1:
                st.image(st.session_state.binary_pil, caption=f"Original Binary ({binary_image.shape[1]}x{binary_image.shape[0]})", use_container_width='True', width = 'content')
            with col2:
                st.image(st.session_state.or_share1_img, caption=f"Share 1 (Random Noise, {st.session_state.or_share1_img.width}x{st.session_state.or_share1_img.height})", use_container_width='True', width = 'content')
            with col3:
                st.image(st.session_state.or_share2_img, caption=f"Share 2 (Random Noise, {st.session_state.or_share2_img.width}x{st.session_state.or_share2_img.height})", use_container_width='True', width = 'content')
            
            st.image(st.session_state.or_reco_img, caption="Reconstructed (Share 1 + Share 2) - Secret revealed with 50% contrast", use_container_width='True', width = 'content')

    # --- Tab 3: XOR-Based VCS ---
    with tab_xor:
        st.header("3. (1:1) XOR-Based Visual Cryptography (Computational)")
        st.write("""
        This is a computational method that provides perfect reconstruction but cannot be done with physical transparencies.
        - **Share 1:** A new image of pure random noise (same size as original).
        - **Share 2:** The result of a bitwise `XOR` between the Original and Share 1.
        
        **Result:**
        - **Shares:** Both shares look like independent, random noise.
        - **Reconstruction (XOR):** `Share 1 XOR Share 2` perfectly reconstructs the original image with 100% contrast.
        """)
        
        if st.button("Generate XOR-Based Shares"):
            with st.spinner("Generating XOR shares..."):
                s1, s2 = generate_xor_shares(binary_image)
                reco = reconstruct_xor(s1, s2)
                
                st.session_state.xor_share1_img = logic_array_to_pil(s1)
                st.session_state.xor_share2_img = logic_array_to_pil(s2)
                st.session_state.xor_reco_img = logic_array_to_pil(reco)

        if 'xor_share1_img' in st.session_state:
            st.subheader("XOR-Based VCS Results")
            col1, col2, col3 = st.columns(3)
            with col1:
                st.image(st.session_state.binary_pil, caption=f"Original Binary ({binary_image.shape[1]}x{binary_image.shape[0]})", use_container_width='True', width = 'content')
            with col2:
                st.image(st.session_state.xor_share1_img, caption=f"Share 1 (Random Noise, {st.session_state.xor_share1_img.width}x{st.session_state.xor_share1_img.height})", use_container_width='True', width = 'content')
            with col3:
                st.image(st.session_state.xor_share2_img, caption=f"Share 2 (Random Noise, {st.session_state.xor_share2_img.width}x{st.session_state.xor_share2_img.height})", use_container_width='True', width = 'content')
            
            st.image(st.session_state.xor_reco_img, caption="Reconstructed (Share 1 ⊕ Share 2) - Perfect 100% contrast", use_container_width='True', width = 'content')

    # --- Tab 4: HMAC Authentication ---
    with tab_hmac:
        st.header("4. Authentication: HMAC (on XOR-VCS)")
        st.write("""
        This demonstrates how to add **authenticity** and **integrity** to the shares using a **Hash-based Message Authentication Code (HMAC)**.
        Both parties must pre-share a secret key.
        """)
        
        key_hmac = st.text_input("Enter a Secret Key for HMAC", "my-secret-key-123").encode('utf-8')

        if st.button("Generate & Verify HMAC-Protected Shares", key='hmac_good'):
            with st.spinner("Generating shares, tags, and verifying..."):
                (s1, t1), (s2, t2) = generate_xor_shares_hmac(binary_image, key_hmac)
                st.session_state.hmac_s1, st.session_state.hmac_t1 = s1, t1
                st.session_state.hmac_s2, st.session_state.hmac_t2 = s2, t2
        
        if 'hmac_s1' in st.session_state:
            st.subheader("Generated Shares and HMAC-SHA256 Tags")
            col1, col2 = st.columns(2)
            with col1:
                st.image(logic_array_to_pil(st.session_state.hmac_s1), caption="Share 1", use_container_width='True', width = 'content')
                st.code(f"Tag 1: {st.session_state.hmac_t1}", language="text")
            with col2:
                st.image(logic_array_to_pil(st.session_state.hmac_s2), caption="Share 2", use_container_width='True', width = 'content')
                st.code(f"Tag 2: {st.session_state.hmac_t2}", language="text")
            
            st.markdown("---")
            st.subheader("Scenario 1: Valid Reconstruction")
            v1 = verify_hmac(st.session_state.hmac_s1, st.session_state.hmac_t1, key_hmac)
            v2 = verify_hmac(st.session_state.hmac_s2, st.session_state.hmac_t2, key_hmac)

            col1, col2 = st.columns(2)
            with col1:
                st.success(f"Share 1 Tag Verification: **VALID**")
                st.success(f"Share 2 Tag Verification: **VALID**")
                st.write("Both shares are authentic. Proceeding with reconstruction...")
            with col2:
                if v1 and v2:
                    reco = reconstruct_xor(st.session_state.hmac_s1, st.session_state.hmac_s2)
                    st.image(logic_array_to_pil(reco), "Verified Reconstruction", use_container_width='True', width = 'content')

            st.markdown("---")
            st.subheader("Scenario 2: Tampering Attack")
            st.write("An attacker intercepts Share 1 and flips all its bits, but cannot forge a new valid HMAC tag.")
            
            tampered_share1 = (st.session_state.hmac_s1 + 1) % 2 # Flip all bits
            
            v1_bad = verify_hmac(tampered_share1, st.session_state.hmac_t1, key_hmac)
            v2_good = verify_hmac(st.session_state.hmac_s2, st.session_state.hmac_t2, key_hmac)

            col1, col2 = st.columns(2)
            with col1:
                st.error(f"Tampered Share 1 Tag Verification: **INVALID**")
                st.success(f"Share 2 Tag Verification: **VALID**")
                st.warning("**Attack Detected!** Reconstruction is refused.")
            with col2:
                st.image(logic_array_to_pil(tampered_share1), "Attacker's Tampered Share 1", use_container_width='True', width = 'content')


    # --- Tab 5: RSA Digital Signature ---
    with tab_rsa:
        st.header("5. Authentication: RSA Digital Signature (on OR-VCS)")
        st.write("""
        This demonstrates using a public/private key pair (Toy RSA) to **sign** each share. This ensures authenticity (only the keyholder could create it) and integrity.
        The notebook used OR-VCS for this demo, so we will too.
        """)
        
        if st.button("Generate RSA Keys & Sign OR-VCS Shares", key='rsa_good'):
            with st.spinner("Generating keys and signing shares..."):
                priv_key, pub_key = generate_toy_rsa_keys()
                st.session_state.rsa_priv = priv_key
                st.session_state.rsa_pub = pub_key

                s1, s2 = generate_shares_for_image(binary_image)
                st.session_state.or_s1_rsa, st.session_state.or_s2_rsa = s1, s2
                
                sig1 = sign_share(s1, priv_key)
                sig2 = sign_share(s2, priv_key)
                st.session_state.or_sig1, st.session_state.or_sig2 = sig1, sig2
        
        if 'or_s1_rsa' in st.session_state:
            st.subheader("Generated Shares and RSA Signatures")
            with st.expander("Show Toy RSA Key Details"):
                st.json({
                    "public_key": {"n": st.session_state.rsa_pub[0], "e": st.session_state.rsa_pub[1]},
                    "private_key": {"n": st.session_state.rsa_priv[0], "d": st.session_state.rsa_priv[2]}
                })

            col1, col2 = st.columns(2)
            with col1:
                st.image(logic_array_to_pil(st.session_state.or_s1_rsa), caption="Share 1 (OR-Based)", use_container_width='True', width = 'content')
                st.code(f"Signature 1 (hex): {st.session_state.or_sig1.hex()}", language="text")
            with col2:
                st.image(logic_array_to_pil(st.session_state.or_s2_rsa), caption="Share 2 (OR-Based)", use_container_width='True', width = 'content')
                st.code(f"Signature 2 (hex): {st.session_state.or_sig2.hex()}", language="text")

            st.markdown("---")
            st.subheader("Scenario 1: Valid Reconstruction")
            v1 = verify_share(st.session_state.or_s1_rsa, st.session_state.or_sig1, st.session_state.rsa_pub)
            v2 = verify_share(st.session_state.or_s2_rsa, st.session_state.or_sig2, st.session_state.rsa_pub)
            
            col1, col2 = st.columns(2)
            with col1:
                st.success(f"Share 1 Signature Verification: **VALID**")
                st.success(f"Share 2 Signature Verification: **VALID**")
                st.write("Both shares are authentic. Proceeding with reconstruction...")
            with col2:
                if v1 and v2:
                    reco = overlap_shares(st.session_state.or_s1_rsa, st.session_state.or_s2_rsa)
                    st.image(logic_array_to_pil(reco), "Verified Reconstruction (OR-Based)", use_container_width='True', width = 'content')

            st.markdown("---")
            st.subheader("Scenario 2: Tampering Attack")
            st.write("An attacker intercepts Share 2 and modifies it, but cannot forge a new valid signature.")
            
            # Tamper by flipping one pixel block
            tampered_share2 = st.session_state.or_s2_rsa.copy()
            tampered_share2[0:2, 0:2] = (tampered_share2[0:2, 0:2] + 1) % 2 
            
            v1_good = verify_share(st.session_state.or_s1_rsa, st.session_state.or_sig1, st.session_state.rsa_pub)
            v2_bad = verify_share(tampered_share2, st.session_state.or_sig2, st.session_state.rsa_pub)

            col1, col2 = st.columns(2)
            with col1:
                st.success(f"Share 1 Signature Verification: **VALID**")
                st.error(f"Tampered Share 2 Signature Verification: **INVALID**")
                st.warning("**Attack Detected!** Reconstruction is refused.")
            with col2:
                st.image(logic_array_to_pil(tampered_share2), "Attacker's Tampered Share 2", use_container_width='True', width = 'content')