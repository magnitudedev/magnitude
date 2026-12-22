// Center the brand tile on a 1024-unit canvas with room for the Dock shadow.
// Snap the inset at each output size so AppKit draws both edges on whole pixels.
// Keep the gentle top-down tint inside the tile without outlining its edges.
import AppKit

let arguments = CommandLine.arguments
guard arguments.count == 3, let tile = NSImage(contentsOfFile: arguments[1]) else {
  FileHandle.standardError.write("usage: render-iconset.swift <tile.svg> <output.iconset>\n".data(using: .utf8)!)
  exit(1)
}
let output = URL(fileURLWithPath: arguments[2])
try FileManager.default.createDirectory(at: output, withIntermediateDirectories: true)

func render(_ pixels: Int, to url: URL) throws {
  let rep = NSBitmapImageRep(bitmapDataPlanes: nil, pixelsWide: pixels, pixelsHigh: pixels, bitsPerSample: 8, samplesPerPixel: 4, hasAlpha: true, isPlanar: false, colorSpaceName: .deviceRGB, bytesPerRow: 0, bitsPerPixel: 0)!
  let scale = CGFloat(pixels) / 1024
  NSGraphicsContext.saveGraphicsState()
  NSGraphicsContext.current = NSGraphicsContext(bitmapImageRep: rep)
  NSGraphicsContext.current!.imageInterpolation = .high
  let shadow = NSShadow()
  shadow.shadowColor = NSColor.black.withAlphaComponent(0.3)
  shadow.shadowOffset = NSSize(width: 0, height: -10 * scale)
  shadow.shadowBlurRadius = 20 * scale
  shadow.set()
  // A slightly larger footprint keeps the dark tile distinct beside light Dock icons.
  let inset = (72 * scale).rounded()
  let rect = NSRect(x: 0, y: 0, width: pixels, height: pixels).insetBy(dx: inset, dy: inset)
  tile.draw(in: rect)
  shadow.shadowColor = nil
  shadow.set()
  let radius = rect.width * 197 / 1024
  NSBezierPath(roundedRect: rect, xRadius: radius, yRadius: radius).addClip()
  NSGradient(starting: NSColor.white.withAlphaComponent(0.12), ending: NSColor.white.withAlphaComponent(0))!.draw(in: rect, angle: -90)
  NSGraphicsContext.restoreGraphicsState()
  try rep.representation(using: .png, properties: [:])!.write(to: url)
}

for size in [16, 32, 128, 256, 512] {
  try render(size, to: output.appendingPathComponent("icon_\(size)x\(size).png"))
  try render(size * 2, to: output.appendingPathComponent("icon_\(size)x\(size)@2x.png"))
}
