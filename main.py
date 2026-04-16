"""
Real-time Duct Cleaning Inference System
DHT11 Temperature Sensor Only Version
Receives DHT11 data from ESP8266 via serial communication
"""

import serial
import serial.tools.list_ports
import pandas as pd
import numpy as np
import joblib
import time
import json
from datetime import datetime
import threading
import queue
import os


class DHT11DuctCleaningSystem:
    """DHT11-based duct cleaning inference system"""

    def __init__(self, model_path='duct_cleaning_dht11_model.pkl',
                 scaler_path='duct_cleaning_dht11_scaler.pkl',
                 serial_port=None, baud_rate=115200):

        print("╔══════════════════════════════════════════════════════╗")
        print("║     DHT11 DUCT CLEANING AI SYSTEM - INITIALIZING    ║")
        print("╚══════════════════════════════════════════════════════╝\n")

        # Load ML model and scaler
        try:
            self.model = joblib.load(model_path)
            self.scaler = joblib.load(scaler_path)
            print("✓ DHT11 AI Model loaded successfully")
        except FileNotFoundError:
            print("✗ Model files not found. Please train the model first.")
            print("  Run: python train_dht11_model.py")
            exit(1)

        # Serial connection
        self.serial_port = serial_port
        self.baud_rate = baud_rate
        self.serial_connection = None
        self.running = False

        # Data buffers
        self.temp_history = []
        self.timestamp_history = []
        self.data_buffer = []
        self.max_buffer_size = 100

        # Alert queue
        self.alert_queue = queue.Queue()

        # System state
        self.cleaning_active = False
        self.cleaning_start_time = None
        self.cleaning_duration = 30  # seconds

        # Feature columns (DHT11 specific)
        self.feature_columns = ['runtime_hours', 'temperature_c',
                                'temp_rate_change', 'inferred_dust_level']

        # Connect to serial
        self.connect_serial()

        # Temperature thresholds for DHT11
        self.temp_warning_threshold = 40
        self.temp_critical_threshold = 45

    def connect_serial(self):
        """Establish serial connection with ESP32"""
        if self.serial_port:
            try:
                self.serial_connection = serial.Serial(
                    port=self.serial_port,
                    baudrate=self.baud_rate,
                    timeout=1,
                    parity=serial.PARITY_NONE,
                    stopbits=serial.STOPBITS_ONE,
                    bytesize=serial.EIGHTBITS
                )
                print(f"✓ Connected to {self.serial_port} at {self.baud_rate} baud")
                return True
            except Exception as e:
                print(f"✗ Failed to connect to {self.serial_port}: {e}")
                return False
        else:
            # Auto-detect ESP8266/Arduino with DHT11
            ports = serial.tools.list_ports.comports()
            print("Scanning for serial devices...")

            for port in ports:
                if any(id in port.description.lower() for id in ['arduino', 'ch340', 'cp210x', 'ftdi', 'usb']):
                    try:
                        self.serial_connection = serial.Serial(
                            port=port.device,
                            baudrate=self.baud_rate,
                            timeout=1
                        )
                        self.serial_port = port.device
                        print(f"✓ Auto-connected to {port.device} ({port.description})")
                        return True
                    except:
                        continue

            print("✗ No DHT11 serial device found")
            print("\nAvailable ports:")
            for port in ports:
                print(f"    - {port.device}: {port.description}")
            return False

    def calculate_temp_rate(self, temperature, timestamp):
        """Calculate rate of temperature change (ΔT/Δt)"""
        self.temp_history.append(temperature)
        self.timestamp_history.append(timestamp)

        # Keep last 5 readings for DHT11 stability
        if len(self.temp_history) > 5:
            self.temp_history.pop(0)
            self.timestamp_history.pop(0)

        if len(self.temp_history) < 2:
            return 0.0

        # Calculate rate of change
        temp_diff = self.temp_history[-1] - self.temp_history[0]
        time_diff = (self.timestamp_history[-1] - self.timestamp_history[0]).total_seconds()

        if time_diff > 0:
            rate = temp_diff / time_diff
            return max(0, rate)  # Non-negative rate for dust accumulation
        return 0.0

    def estimate_dust_level_dht11(self, runtime, temperature, temp_rate):
        """Infer dust accumulation level from DHT11 temperature data"""
        # DHT11-specific dust inference algorithm
        base_dust = runtime * 1.2

        # Temperature above normal operating range (30°C)
        temp_above_normal = max(0, temperature - 30)
        temp_factor = temp_above_normal * 3

        # Rate factor - rapid temperature increase indicates dust
        rate_factor = temp_rate * 40

        # Combined dust estimation
        dust_level = base_dust + temp_factor + rate_factor

        # Add small random variation
        dust_level += np.random.normal(0, 2)

        return min(100, max(0, dust_level))

    def parse_dht11_data(self, line):
        """
        Parse DHT11 sensor data from ESP8266
        Expected format: {"temp": 28.5, "humidity": 65.2, "runtime": 12.5}
        Or CSV format: 28.5,65.2,12.5
        """
        try:
            line = line.strip()
            if not line:
                return None

            # Try JSON format first
            try:
                data = json.loads(line)
                if 'temp' in data:
                    temperature = float(data['temp'])
                    runtime = float(data.get('runtime', 0))
                    humidity = float(data.get('humidity', 0))
                else:
                    return None
            except:
                # Try CSV format (temperature, humidity, runtime)
                try:
                    parts = line.split(',')
                    if len(parts) >= 3:
                        temperature = float(parts[0])
                        humidity = float(parts[1])
                        runtime = float(parts[2])
                    else:
                        return None
                except:
                    return None

            # Validate DHT11 temperature range
            if 0 <= temperature <= 60:
                return {
                    'temperature': temperature,
                    'humidity': humidity,
                    'runtime': runtime
                }
            else:
                print(f"⚠ Invalid DHT11 reading: {temperature}°C")
                return None

        except Exception as e:
            print(f"✗ Error parsing DHT11 data: {e}")
            return None

    def predict_cleaning_dht11(self, sensor_data):
        """Predict if cleaning is needed based on DHT11 data only"""
        try:
            # Extract DHT11 features
            runtime = float(sensor_data['runtime'])
            temperature = float(sensor_data['temperature'])

            # Calculate derived features
            current_time = datetime.now()
            temp_rate = self.calculate_temp_rate(temperature, current_time)
            dust_level = self.estimate_dust_level_dht11(runtime, temperature, temp_rate)

            # Prepare feature vector
            features = pd.DataFrame([[runtime, temperature, temp_rate, dust_level]],
                                    columns=self.feature_columns)

            # Scale features
            features_scaled = self.scaler.transform(features)

            # Predict
            cleaning_needed = self.model.predict(features_scaled)[0]
            probability = self.model.predict_proba(features_scaled)[0]

            # Confidence score
            if cleaning_needed == 1:
                confidence = probability[1]
                alert_level = 'CRITICAL' if confidence > 0.85 else 'WARNING'
            else:
                confidence = probability[0]
                alert_level = 'NORMAL'

            # Store in buffer
            data_record = {
                'timestamp': current_time,
                'runtime': runtime,
                'temperature': temperature,
                'temp_rate': temp_rate,
                'dust_level': dust_level,
                'cleaning_needed': bool(cleaning_needed),
                'confidence': confidence,
                'alert_level': alert_level
            }

            self.data_buffer.append(data_record)
            if len(self.data_buffer) > self.max_buffer_size:
                self.data_buffer.pop(0)

            # Add to alert queue if cleaning needed with sufficient confidence
            if cleaning_needed == 1 and confidence > 0.7:
                self.alert_queue.put(data_record)

            return data_record

        except Exception as e:
            print(f"✗ Prediction error: {e}")
            return None

    def send_cleaning_command_dht11(self, duration=30):
        """Send cleaning command to ESP8266 with DHT11"""
        if self.serial_connection and self.serial_connection.is_open:
            try:
                command = {
                    'cmd': 'CLEAN',
                    'duration': duration,
                    'source': 'DHT11_AI',
                    'timestamp': datetime.now().isoformat()
                }
                cmd_str = json.dumps(command) + '\n'
                self.serial_connection.write(cmd_str.encode())
                self.cleaning_active = True
                self.cleaning_start_time = datetime.now()
                self.cleaning_duration = duration
                print(f"\n🔔 CLEANING ACTIVATED - Duration: {duration}s")
                return True
            except Exception as e:
                print(f"✗ Failed to send cleaning command: {e}")
                return False
        return False

    def start_dht11_monitoring(self):
        """Start real-time monitoring of DHT11 sensor data"""
        if not self.serial_connection or not self.serial_connection.is_open:
            print("✗ No DHT11 serial connection available")
            print("\nStarting in SIMULATION mode...")
            self.simulate_dht11_data()
            return

        self.running = True
        print("\n" + "=" * 60)
        print("   DHT11 DUCT CLEANING SYSTEM - REAL-TIME MONITORING")
        print("=" * 60)
        print("\nWaiting for DHT11 sensor data...")
        print("Press Ctrl+C to stop\n")

        # Clear serial buffer
        self.serial_connection.reset_input_buffer()

        # Start alert handler thread
        alert_thread = threading.Thread(target=self.handle_dht11_alerts, daemon=True)
        alert_thread.start()

        try:
            while self.running:
                if self.serial_connection.in_waiting:
                    try:
                        line = self.serial_connection.readline().decode('utf-8', errors='ignore').strip()

                        if line:
                            # Parse DHT11 data
                            dht11_data = self.parse_dht11_data(line)

                            if dht11_data:
                                # Predict cleaning need
                                result = self.predict_cleaning_dht11(dht11_data)

                                if result:
                                    # Display status
                                    self.display_dht11_status(result)

                                    # Auto-trigger cleaning if needed
                                    if result['cleaning_needed'] and result['confidence'] > 0.75:
                                        if not self.cleaning_active:
                                            self.send_cleaning_command_dht11(duration=25)

                    except UnicodeDecodeError:
                        continue
                    except Exception as e:
                        print(f"✗ Serial read error: {e}")

                # Check if cleaning is still active
                self.check_cleaning_status()

                time.sleep(0.5)  # DHT11 typically needs 2 seconds between readings

        except KeyboardInterrupt:
            print("\n\n🛑 Monitoring stopped by user")
        finally:
            self.stop_monitoring()

    def simulate_dht11_data(self):
        """Simulate DHT11 sensor data for testing"""
        print("\n" + "=" * 60)
        print("   DHT11 SIMULATION MODE - TESTING ONLY")
        print("=" * 60)
        print("\nGenerating simulated DHT11 readings...\n")

        self.running = True
        runtime = 0

        # Start alert handler
        alert_thread = threading.Thread(target=self.handle_dht11_alerts, daemon=True)
        alert_thread.start()

        try:
            while self.running:
                runtime += 0.5  # Increment runtime

                # Simulate DHT11 temperature with dust accumulation pattern
                if runtime < 24:
                    # Normal operation
                    temp = np.random.normal(28, 1.5)
                elif runtime < 48:
                    # Gradual increase
                    temp = np.random.normal(32 + (runtime - 24) * 0.3, 2)
                else:
                    # Heavy dust condition
                    temp = np.random.normal(42 + (runtime - 48) * 0.2, 2.5)

                # Add some random spikes
                if np.random.random() < 0.1:
                    temp += np.random.normal(5, 1)

                # Simulate DHT11 humidity
                humidity = np.random.normal(60, 10)

                # Create simulated data
                sim_data = {
                    'temperature': np.clip(temp, 20, 60),
                    'humidity': np.clip(humidity, 20, 90),
                    'runtime': runtime
                }

                # Predict cleaning need
                result = self.predict_cleaning_dht11(sim_data)

                if result:
                    self.display_dht11_status(result)

                    # Auto-trigger cleaning in simulation
                    if result['cleaning_needed'] and result['confidence'] > 0.75:
                        if not self.cleaning_active:
                            self.send_cleaning_command_dht11(duration=20)

                time.sleep(2)  # DHT11 sampling rate

        except KeyboardInterrupt:
            print("\n\n🛑 Simulation stopped")

    def handle_dht11_alerts(self):
        """Handle DHT11-based cleaning alerts"""
        while self.running:
            try:
                alert = self.alert_queue.get(timeout=1)
                if alert:
                    print("\n" + "🔥" * 30)
                    print("⚠️  DHT11 - DUCT CLEANING ALERT ⚠️")
                    print(f"Time: {alert['timestamp'].strftime('%H:%M:%S')}")
                    print(f"Temperature: {alert['temperature']:.1f}°C")
                    print(f"Dust Level: {alert['dust_level']:.1f}%")
                    print(f"Temperature Rise Rate: {alert['temp_rate']:.3f}°C/s")
                    print(f"Confidence: {alert['confidence']:.2%}")
                    print(f"Alert Level: {alert['alert_level']}")
                    print("🔥" * 30 + "\n")
            except queue.Empty:
                continue

    def display_dht11_status(self, result):
        """Display DHT11-based system status"""
        timestamp = result['timestamp'].strftime('%H:%M:%S')

        # Status icon
        if result['cleaning_needed']:
            status_icon = "🔥"
            status_text = "CLEANING NEEDED"
        else:
            status_icon = "✓"
            status_text = "NORMAL"

        # Temperature color indicator
        temp = result['temperature']
        if temp >= 45:
            temp_indicator = "🔴 CRITICAL"
        elif temp >= 40:
            temp_indicator = "🟡 WARNING"
        elif temp >= 35:
            temp_indicator = "🟢 ELEVATED"
        else:
            temp_indicator = "⚪ NORMAL"

        # Display formatted output
        print(f"\n[{timestamp}] {status_icon} {status_text}")
        print(f"   🌡️  Temp: {temp:.1f}°C [{temp_indicator}]")
        print(f"   ⏱️  Runtime: {result['runtime']:.1f}h")
        print(f"   📊 Dust: {result['dust_level']:.1f}% | Rate: {result['temp_rate']:.3f}°C/s")

        # Confidence bar
        conf = result['confidence']
        bar_length = 20
        filled = int(conf * bar_length)
        bar = '█' * filled + '░' * (bar_length - filled)
        print(f"   🎯 Confidence: [{bar}] {conf:.1%}")

        # Cleaning status
        if self.cleaning_active:
            elapsed = (datetime.now() - self.cleaning_start_time).seconds
            remaining = max(0, self.cleaning_duration - elapsed)
            print(f"   🧹 CLEANING ACTIVE - {remaining}s remaining")

    def check_cleaning_status(self):
        """Check and update cleaning status"""
        if self.cleaning_active:
            elapsed = (datetime.now() - self.cleaning_start_time).seconds
            if elapsed >= self.cleaning_duration:
                self.cleaning_active = False
                print("\n✅ Cleaning cycle completed")
                print("   System returned to normal monitoring mode\n")

    def stop_monitoring(self):
        """Stop monitoring and close serial connection"""
        self.running = False
        if self.serial_connection and self.serial_connection.is_open:
            self.serial_connection.close()
            print("✓ Serial connection closed")

    def get_system_report(self):
        """Generate DHT11 system performance report"""
        if not self.data_buffer:
            return "No data available"

        df = pd.DataFrame(self.data_buffer)

        print("\n" + "=" * 60)
        print("   DHT11 DUCT CLEANING SYSTEM - PERFORMANCE REPORT")
        print("=" * 60)

        report = f"""
📊 SYSTEM STATISTICS
   Total Readings: {len(df)}
   Cleaning Triggers: {df['cleaning_needed'].sum()}
   Cleaning Rate: {(df['cleaning_needed'].mean() * 100):.1f}%

🌡️  TEMPERATURE ANALYSIS
   Average: {df['temperature'].mean():.1f}°C
   Maximum: {df['temperature'].max():.1f}°C
   Minimum: {df['temperature'].min():.1f}°C
   Std Dev: {df['temperature'].std():.1f}°C

📈 DUST LEVEL ANALYSIS
   Average Dust: {df['dust_level'].mean():.1f}%
   Peak Dust: {df['dust_level'].max():.1f}%

⏱️  OPERATIONAL METRICS
   Average Runtime before cleaning: {df[df['cleaning_needed']]['runtime'].mean():.1f}h
   System Uptime: {df['runtime'].max():.1f}h
        """
        print(report)
        print("=" * 60)


def main():
    """Main function for DHT11 duct cleaning system"""

    print("\n" + "╔" + "═" * 58 + "╗")
    print("║     DHT11 AI-ENABLED SELF-CLEANING DUCT SYSTEM v1.0     ║")
    print("╚" + "═" * 58 + "╝\n")

    # Initialize DHT11 system
    system = DHT11DuctCleaningSystem()

    # Check if model files exist
    if not os.path.exists('duct_cleaning_dht11_model.pkl'):
        print("\n⚠️  DHT11 model not found!")
        print("   Please train the model first using:")
        print("   python train_dht11_model.py\n")

        response = input("   Would you like to train the model now? (y/n): ")
        if response.lower() == 'y':
            exec(open('train_dht11_model.py').read())
        else:
            print("\n   Exiting system...")
            return

    # Start monitoring
    system.start_dht11_monitoring()


if __name__ == "__main__":
    main()