"""
Pont MQTT vers WebSocket pour Dashboard
Reçoit les données du Sender et les republie sur un port WebSocket accessible au navigateur
"""

import json
import paho.mqtt.client as mqtt
import asyncio
import websockets
import threading

# Liste des clients WebSocket connectés
connected_clients = set()
loop = None

def on_connect(client, userdata, flags, rc, properties):
    if rc == 0:
        print("✅ Connecté au broker MQTT")
        client.subscribe("ecg/data")
        client.subscribe("ecg/metrics")
        client.subscribe("ecg/alerts")
        client.subscribe("ecg/reconstructed")
        print("📡 Abonné aux topics: ecg/data, ecg/metrics, ecg/alerts, ecg/reconstructed")
    else:
        print(f"❌ Échec de connexion: {rc}")

def on_message(client, userdata, msg):
    try:
        data = json.loads(msg.payload.decode())
        message = json.dumps(data)
        
        # Envoyer à tous les clients WebSocket
        if connected_clients and loop:
            asyncio.run_coroutine_threadsafe(broadcast(message), loop)
    except Exception as e:
        print(f"❌ Erreur: {e}")

async def broadcast(message):
    """Envoie le message à tous les clients WebSocket"""
    if connected_clients:
        websockets.broadcast(connected_clients, message)

async def handler(websocket):
    """Gère les connexions WebSocket"""
    print(f"🔌 Nouveau client WebSocket connecté")
    connected_clients.add(websocket)
    
    try:
        # Garder la connexion ouverte
        async for message in websocket:
            pass  # Le client peut envoyer des messages (pas utilisé pour l'instant)
    except websockets.exceptions.ConnectionClosed:
        pass
    finally:
        connected_clients.discard(websocket)
        print(f"❌ Client WebSocket déconnecté ({len(connected_clients)} restant(s))")

async def start_websocket_server():
    """Démarre le serveur WebSocket"""
    global loop
    loop = asyncio.get_event_loop()
    print("🌐 Démarrage du serveur WebSocket sur ws://localhost:8765")
    async with websockets.serve(handler, "localhost", 8765):
        await asyncio.Future()  # run forever

def start_mqtt_client():
    """Démarre le client MQTT"""
    client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
    client.on_connect = on_connect
    client.on_message = on_message
    
    print("🔌 Connexion au broker MQTT...")
    client.connect("localhost", 1883, 60)
    client.loop_start()
    return client

if __name__ == "__main__":
    print("=" * 60)
    print("🌉 Pont MQTT → WebSocket pour Dashboard ECG")
    print("=" * 60)
    
    # Démarrer le client MQTT
    mqtt_client = start_mqtt_client()
    
    # Démarrer le serveur WebSocket
    try:
        asyncio.run(start_websocket_server())
    except KeyboardInterrupt:
        print("\n⚠️  Arrêt du pont...")
        mqtt_client.loop_stop()
        mqtt_client.disconnect()
        print("✅ Pont arrêté")
