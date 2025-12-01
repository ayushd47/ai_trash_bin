"""
serial_test.py - Test if Python can talk to Arduino
"""

import serial
import time
from serial.tools import list_ports

def find_arduino():
    """Find Arduino port"""
    ports = list_ports.comports()
    for port in ports:
        print(f"Found: {port.device} - {port.description}")
        if 'Arduino' in port.description or 'CH340' in port.description:
            return port.device
    return ports[0].device if ports else None

def test_serial():
    port = find_arduino()
    if not port:
        print("❌ No serial ports found!")
        return
    
    print(f"🔌 Trying to connect to {port}...")
    
    try:
        # Try different baud rates
        for baud in [9600, 115200, 57600, 38400]:
            print(f"🔄 Testing baud rate {baud}...")
            try:
                ser = serial.Serial(port, baud, timeout=1)
                time.sleep(2)  # Wait for Arduino reset
                
                # Send test commands
                test_commands = ['A', 'S', 'D', 'F']
                for cmd in test_commands:
                    print(f"📤 Sending: {cmd}")
                    ser.write(cmd.encode())
                    ser.flush()
                    
                    # Read response
                    time.sleep(0.5)
                    if ser.in_waiting > 0:
                        response = ser.readline().decode('utf-8', errors='ignore').strip()
                        print(f"📥 Arduino: {response}")
                    else:
                        print("📥 No response from Arduino")
                    
                    time.sleep(1)  # Wait between commands
                
                ser.close()
                print("✅ Serial test completed!")
                return
                
            except Exception as e:
                print(f"❌ Failed with baud {baud}: {e}")
                continue
                
    except Exception as e:
        print(f"❌ Serial test failed: {e}")

if __name__ == "__main__":
    test_serial()