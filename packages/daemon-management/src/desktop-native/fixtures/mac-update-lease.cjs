const native = require(process.argv[2])
const acquired = native.acquireMacUpdateLease(process.argv[3], process.argv[4] === 'Exclusive')
process.stdout.write(acquired === null ? 'busy\n' : 'ready\n')
if (acquired !== null) {
  process.stdin.resume()
  process.stdin.on('end', () => {
    if (acquired.lease !== null) native.releaseMacUpdateLease(acquired.lease)
    process.exit(0)
  })
}
